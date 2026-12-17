"""Devices Module."""

import asyncio
import inspect
import logging
import sys
import time
from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from string import ascii_letters, digits
from typing import Callable, List, Tuple, Union, cast

import nidaqmx.constants as ni_consts
import numpy as np
from matplotlib.patches import Ellipse
from nidaqmx.errors import DaqError

from gui.widgets import QtWidgetAccess, QtWidgetCollection
from logic.drivers import UC480, Ftd2xx, NIDAQmx, PyVISA, Spinnaker
from logic.scan_patterns import ScanPatternAO
from logic.timeout import TIMEOUT_INTERVAL
from utilities.dialog import ErrorDialog
from utilities.errors import DeviceCheckerMetaClass, DeviceError, IOError, err_hndlr
from utilities.file_utilities import load_object, save_object
from utilities import fit_tools
from utilities.fit_tools import FitError, find_dark_core, linear_fit, ring_balance
from utilities.helper import (
    Gate,
    Limits,
    Vector,
    deep_getattr,
    generate_numbers_from_string,
    str_to_num,
)


@dataclass
class DeviceAttrs:
    log_ref: str
    param_widgets: QtWidgetCollection = None
    led_color: str = "green"
    synced_dvc_attrs: List[Tuple[str, str]] = None


class BaseDevice:
    """Doc."""

    log_ref: str

    def __init__(self, attrs, app, **kwargs):

        self.icon_dict = app.icon_dict

        # set basic device attributes
        self.log_ref = attrs.log_ref
        self.led_icon = app.icon_dict[f"led_{attrs.led_color}"]
        self.error_display = QtWidgetAccess(
            "deviceErrorDisplay", "QLineEdit", "main", True
        ).hold_widget(app.gui.main)
        # assign widgets
        widget_dict = attrs.param_widgets.hold_widgets(app.gui).gui_to_dict(app.gui)
        [setattr(self, key, val) for key, val in widget_dict.items()]
        # assign synched attributes
        if attrs.synced_dvc_attrs:
            for attr_name, deep_attr in attrs.synced_dvc_attrs:
                setattr(self, attr_name, deep_getattr(app, deep_attr))

        self.error_dict = None
        self._app_loop = app.loop
        self._app_gui = app.gui
        super().__init__(**kwargs)

        self.switch_widget: QtWidgetAccess

    def change_icons(self, command, **kwargs):
        """Doc."""

        def set_icon_wdgts(
            led_icon, has_switch: bool, switch_icon=None, led_widget_name="led_widget"
        ):
            """Doc."""

            getattr(self, led_widget_name).set(led_icon)
            if has_switch:
                self.switch_widget.set(switch_icon)

        has_switch = hasattr(self, "switch_widget")
        if command == "on":
            set_icon_wdgts(self.led_icon, has_switch, self.icon_dict["switch_on"], **kwargs)
        elif command == "off":
            set_icon_wdgts(
                self.icon_dict["led_off"], has_switch, self.icon_dict["switch_off"], **kwargs
            )
        elif command == "error":
            set_icon_wdgts(self.icon_dict["led_red"], False, **kwargs)

    def close(self):
        """Defualt device close(). Some classes override this."""

        self.toggle(False)

    def toggle_led_and_switch(self, is_being_switched_on: bool, should_change_icons=True):
        """Toggle the device's LED widget ON/OFF"""

        if not self.error_dict and should_change_icons:
            self.change_icons("on" if is_being_switched_on else "off")

    def disable_switch(self) -> None:
        """Disable the GUI switch for the device (used to avoid further errors)"""

        with suppress(AttributeError):  # Device has no switch
            self.switch_widget.obj.setEnabled(False)
            self.switch_widget.obj.setToolTip(
                f"{self.log_ref} switch is disabled due to device error. Press LED for details."
            )

    def enable_switch(self) -> None:
        """Disable the GUI switch for the device (used to avoid further errors)"""

        with suppress(AttributeError):  # Device has no switch
            self.switch_widget.obj.setEnabled(True)
            self.switch_widget.obj.setToolTip(f"Toggle {self.log_ref}.")


class SimpleDODevice(BaseDevice, NIDAQmx, metaclass=DeviceCheckerMetaClass):
    """ON/OFF NIDAQmx-controlled device (excitation laser, depletion shutter, TDC)."""

    off_timer_min = 60

    def __init__(self, *args):
        super().__init__(
            *args,
            task_types=("do",),
        )
        self.turn_on_time = None
        with suppress(DeviceError):
            self.toggle(False)

    def toggle(self, is_being_switched_on):
        """Doc."""

        try:
            self.digital_write(self.address, is_being_switched_on)
        except DaqError:
            exc = IOError(
                f"NI device address ({self.address}) is wrong, or data acquisition board is unplugged"
            )
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.toggle_led_and_switch(is_being_switched_on)
            self.is_on = is_being_switched_on
            self.turn_on_time = time.perf_counter() if is_being_switched_on else None

    @contextmanager
    def use(self, should_toggle=True):
        """Turn ON, do stuff, turn OFF"""

        if should_toggle:
            self.toggle(True)

        try:
            yield

        finally:
            if should_toggle:
                self.toggle(False)


class FastGatedSPAD(BaseDevice, Ftd2xx, metaclass=DeviceCheckerMetaClass):
    """Doc."""

    attrs = DeviceAttrs(
        log_ref="Fast-Gated SPAD",
        param_widgets=QtWidgetCollection(
            led_widget=("ledSPAD", "QIcon", "main", True),
            gate_led_widget=("ledGate", "QIcon", "main", True),
            set_gate_width_wdgt=("spadGateWidth", "QSpinBox", "main", True),
            eff_gate_width_wdgt=("spadEffGateWidth", "QSpinBox", "main", True),
            mode=("spadMode", "QLineEdit", "main", True),
            temperature_c=("spadTemp", "QDoubleSpinBox", "main", True),
            description=("spadDescription", "QLineEdit", "settings", False),
            baud_rate=("spadBaudRate", "QSpinBox", "settings", False),
            timeout_ms=("spadTimeout", "QSpinBox", "settings", False),
            laser_freq_mhz=("TDClaserFreq", "QSpinBox", "settings", False),
        ),
    )

    update_interval_s = 1
    gate_width_limits = Limits(10000, 98000)

    code_attr_dict = {
        "VPOL": "is_on",
        "FR": "mode",
        "ERR": "error",
        "VT": "input_thresh_mv",
        "SE": "pulse_edge",
        "TS": "trigger_select",
        "GF": "gate_freq_hz",
        "TO": "gate_width_ps",
        "TK": "temperature",
        "HO": "hold_off",
        "CT": "avalanch_thresh",
        "CE": "excess_bias",
        "CC": "current",
    }

    # NOTE: see jupyter notebook ('Getting SPAD settings calibration using linear fits') for details on how these were measured
    lin_fit_consts_dict = {
        "hold_off_ns": (3.0, 18.0),
        "avalanch_thresh_mv": (-2.0, 400.0),
        "excess_bias_v": (-0.02409447, 6.9712588),
        "current_ma": (-0.45454545, 115.45454545),
    }

    def __init__(self, app):
        super().__init__(
            self.attrs,
            app,
        )
        # TODO: unite the two devices...
        self.delayer_dvc = app.devices.delayer
        self.delayer_dvc.spad_dvc = self
        self.is_on = False
        try:
            self.toggle(True)
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.purge(True)
            self._app_loop.create_task(self.toggle_mode("free running"))
            self.lower_gate_ns = 0
            self.gate_ns = Gate()
            self.is_paused = False  # used when ceding control to MPD interface
            self.settings = {}

    def toggle(self, should_turn_on: bool):
        """Doc."""

        if should_turn_on:
            self.open_instrument()
        else:
            self.close_instrument()
        self.toggle_led_and_switch(should_turn_on)

    def pause(self, should_pause: bool) -> None:
        """Doc."""

        try:
            self.is_paused = should_pause
            self.toggle(not should_pause)
        except IOError as exc:
            self.is_paused = not should_pause
            if not exc.__str__() == f"{self.log_ref} MPD interface not closed!":
                err_hndlr(exc, sys._getframe(), locals(), dvc=self)

    async def get_stats(self) -> None:
        """Doc."""

        was_on = self.is_on

        try:
            responses, command = await self.mpd_command([("AQ", None), ("DC", None)])
        except ValueError:
            print(f"{self.log_ref} did not respond to stats query ('{command}')")
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            # get a dictionary of read values instead of codes
            with suppress(TypeError, KeyError):
                stats_dict = {
                    self.code_attr_dict[str_.rstrip(digits + "-")]: str_to_num(
                        str_.lstrip(ascii_letters)
                    )
                    for str_ in responses
                    if str_.startswith(tuple(self.code_attr_dict.keys()))
                }

                # raise error if one is encountered in the responses
                if stats_dict.get("error"):
                    self.change_icons("error")
                    exc_ = DeviceError(f"{self.log_ref} error number {stats_dict['error']}.")
                    err_hndlr(exc_, sys._getframe(), locals(), dvc=self)

                # set attributes based on 'stats_dict'
                self.is_on = bool(stats_dict["is_on"])
                self.settings["mode"] = "free running" if stats_dict["mode"] == 1 else "external"
                self.settings["input_thresh_mv"] = stats_dict["input_thresh_mv"]
                self.settings["pulse_edge"] = "falling" if stats_dict["mode"] == 1 else "rising"
                self.settings["gate_freq_mhz"] = stats_dict["gate_freq_hz"] * 1e-6
                self.settings["gate_width_ns"] = stats_dict["gate_width_ps"] * 1e-3
                self.settings["temperature_c"] = stats_dict["temperature"] / 10 - 273

                # The following properties are derived from fitting set values (in MPD interface) to obtained values from 'DC' command,
                # and using said fits to estimate the actual setting (returned values are module-specific)
                for attr_name, beta in self.lin_fit_consts_dict.items():
                    _, response_name_flipped = attr_name[::-1].split("_", maxsplit=1)
                    response_name = response_name_flipped[::-1]
                    calc_value = round(linear_fit(stats_dict[response_name], *beta))
                    self.settings[attr_name] = calc_value

                # Write to widgets
                self.attrs.param_widgets.obj_to_gui(self._app_gui, self.settings)

        # Gating
        self.settings["gate_ns"] = (
            self.gate_ns if self.settings.get("mode") == "external" else Gate()
        )

        if was_on != self.is_on:
            self.toggle_led_and_switch(self.is_on)

    async def set_gate(self):
        """Doc."""
        # TODO: this should probably be united with 'set_lower_gate()' (delayer)

        # set the maximum possible gate width according to the lower gate chosen
        laser_period_ns = round(1 / (self.laser_freq_mhz * 1e6) * 1e9)
        # calculating the maximal pulse width (subtracting extra 2 ns to be safe)
        gate_width_ns = round(laser_period_ns - self.lower_gate_ns - 2)

        # setting the gate width
        await self.set_gate_width(gate_width_ns)
        self.gate_ns = Gate(hard_gate=(self.lower_gate_ns, gate_width_ns))

    async def toggle_mode(self, mode: str) -> None:
        """Doc."""

        mode_cmnd_dict = {"free running": "FR", "external": "GM"}
        with suppress(IOError):  # TESTESTEST
            await self.mpd_command(
                [("TS0", Limits(0, 1)), (mode_cmnd_dict[mode], None), ("AD", None)]
            )

    async def set_gate_width(self, gate_width_ns=None):
        """Doc."""

        if gate_width_ns is None:  # Manually set from GUI # TODO: is this needed?
            gate_width_ps = round(self.set_gate_width_wdgt.get() * 1e3)
        else:
            gate_width_ps = round(gate_width_ns * 1e3)

        response, _ = await self.mpd_command(
            [
                (f"TO{gate_width_ps}", self.gate_width_limits),
                ("AD", None),
            ]
        )

        with suppress(TypeError):  # response is empty?
            effective_gatewidth_ns = int(next(generate_numbers_from_string(response)) * 1e-3)
            self.eff_gate_width_wdgt.set(effective_gatewidth_ns)


class PicoSecondDelayer(BaseDevice, Ftd2xx, metaclass=DeviceCheckerMetaClass):
    """Doc."""

    attrs = DeviceAttrs(
        log_ref="Pico-Second Delayer",
        param_widgets=QtWidgetCollection(
            led_widget=("ledPSD", "QIcon", "main", True),
            switch_widget=("psdSwitch", "QIcon", "main", True),
            set_delay_wdgt=("psdDelay", "QSpinBox", "main", True),
            _eff_delay_ns=("psdEffDelay", "QSpinBox", "main", True),
            description=("psdDescription", "QLineEdit", "settings", False),
            baud_rate=("psdBaudRate", "QSpinBox", "settings", False),
            timeout_ms=("psdTimeout", "QSpinBox", "settings", False),
            threshold_mV=("psdThreshold_mV", "QSpinBox", "settings", False),
            freq_divider=("psdFreqDiv", "QSpinBox", "settings", False),
            # NOTE: sync_delay_ns was by measuring a detector-gated sample, getting its actual delay by syncing to the laser sample's (below) TDC calibration
            _sync_delay_ns=("syncDelay", "QDoubleSpinBox", "settings", True),
        ),
    )

    update_interval_s = 1

    psd_delay_limits_ps = Limits(1, 49090)
    pulsewidth_limits_ns = Limits(1, 250)
    _sync_delay_ns: QtWidgetAccess
    _eff_delay_ns: QtWidgetAccess
    spad_dvc: FastGatedSPAD
    set_delay_wdgt: QtWidgetAccess

    def __init__(self, app):
        super().__init__(self.attrs, app)
        try:
            self.open_instrument()
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.purge(True)
            self.settings = dict(sync_delay_ns=self.sync_delay_ns)
            try:
                self._app_loop.create_task(
                    self.mpd_command(
                        [
                            ("EM0", Limits(0, 1)),  # cancel echo mode
                            (f"SH{self.threshold_mV}", Limits(-2000, 2000)),  # set input threshold
                            (f"SV{self.freq_divider}", Limits(1, 999)),  # set frequency divider
                        ]
                    )
                )

            except ValueError as exc:
                exc = IOError(f"{self.log_ref} did not respond to initialization commands [{exc}]")
                err_hndlr(exc, sys._getframe(), locals(), dvc=self)
                self.effective_delay_ns = 0

        self.is_on = False

    # TODO: can these be set dynamically for all device widgets? is it even a good idea?
    @property
    def sync_delay_ns(self):
        return self._sync_delay_ns.get()

    @sync_delay_ns.setter
    def sync_delay_ns(self, val_ns: float):
        self._sync_delay_ns.set(val_ns)

    @property
    def eff_delay_ns(self):
        return self._eff_delay_ns.get()

    @eff_delay_ns.setter
    def eff_delay_ns(self, val_ns: float):
        self._eff_delay_ns.set(val_ns)

    async def toggle(self, is_being_switched_on: bool):
        """Doc."""

        try:
            await self.mpd_command(
                (f"EO{int(is_being_switched_on)}", Limits(0, 1))
            )  # enable/disable output
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            # switch detector mode accordingly
            await self.spad_dvc.toggle_mode("external" if is_being_switched_on else "free running")
            self.toggle_led_and_switch(is_being_switched_on)
            self.is_on = is_being_switched_on

            # get existing settings to ensure consistency (show in GUI - should be the same as requested)
            response, _ = await self.mpd_command([("RD", None), ("RP", None)])
            current_delay_ps, current_pulse_width_ns = cast(List[str], response)
            self.eff_delay_ns = (
                int(cast(str, current_pulse_width_ns)) + int(cast(str, current_delay_ps)) * 1e-3
            )
            lower_gate_ns = self.eff_delay_ns - self.sync_delay_ns
            self.set_delay_wdgt.set(lower_gate_ns)

    async def close(self):
        """
        Both 'toggle' and 'mpd_command' are coroutines - they must be awaited, or the
        delayer output is never switched off and the device is left out of echo mode
        (and Python warns that the coroutine was never awaited).
        """

        await self.toggle(False)
        try:
            await self.mpd_command(("EM1", Limits(0, 1)))  # return to echo mode (for MPD software)
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        self.close_instrument()

    async def set_lower_gate(self, lower_gate_ns=None):
        """
        Set the delay according to the chosen lower gate in ns.
        This is achieved by a combination of setting the pulse width as a mechanism of coarse delay,
        and on top of that setting the signal delay in picoseconds.
        The approptiate value for each is automatically found by calibrating ahead of time the delay needed
        for syncronizing the laser pulse with the fluorescence pulse.
        (See the 'Laser Propagation Time Calibration' Jupyter Notebook)
        """

        lower_gate_ns = lower_gate_ns or self.set_delay_wdgt.get()

        try:
            # add the synchronized delay time
            req_total_delay_ns = self.sync_delay_ns + lower_gate_ns

            # ensure pulsewidth step doesn't go past 'req_delay_ns' by subtracting 5 ns (steps are 3 or 4 ns)
            # yet stays close so all relevant gates are still reachable with the PSD delay (up to ~50 ns)
            req_pulsewidth_ns = round((req_total_delay_ns - 5))
            response, _ = await self.mpd_command(
                (f"SP{req_pulsewidth_ns}", self.pulsewidth_limits_ns)
            )
            pulsewidth_ns = int(str_to_num(response))

            req_psd_delay_ps = round((req_total_delay_ns - pulsewidth_ns) * 1e3)
            response, _ = await self.mpd_command(
                (f"SD{req_psd_delay_ps}", self.psd_delay_limits_ps)
            )
            psd_delay_ps = int(str_to_num(response))
        except TypeError:
            # TESTESTEST
            pass
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            # Show delay in GUI
            self.eff_delay_ns = pulsewidth_ns + psd_delay_ps * 1e-3

            self.settings["pulsewidth_ns"] = pulsewidth_ns
            self.settings["psd_delay_ns"] = psd_delay_ps * 1e-3
            self.settings["effective_delay_ns"] = self.eff_delay_ns

            # keep the chosen gate in spad device (where it is relevant)
            self.spad_dvc.lower_gate_ns = lower_gate_ns

    def calibrate_sync_time(self):
        """Doc."""

        self.sync_delay_ns = self.eff_delay_ns
        self.settings["sync_delay_ns"] = self.sync_delay_ns


class TDC(SimpleDODevice):
    """Controls time-to-digital converter ON/OFF switch"""

    attrs = DeviceAttrs(
        log_ref="TDC",
        param_widgets=QtWidgetCollection(
            led_widget=("ledTdc", "QIcon", "main", True),
            address=("TDCaddress", "QLineEdit", "settings", False),
            data_vrsn=("TDCdataVersion", "QLineEdit", "settings", False),
            laser_freq_mhz=("TDClaserFreq", "QSpinBox", "settings", False),
            fpga_freq_mhz=("TDCFPGAFreq", "QSpinBox", "settings", False),
            tdc_vrsn=("TDCversion", "QSpinBox", "settings", False),
        ),
    )

    def __init__(self, app):
        super().__init__(self.attrs, app)


class UM232H(BaseDevice, Ftd2xx, metaclass=DeviceCheckerMetaClass):
    """
    Represents the FTDI chip used to transfer data from the FPGA
    to the PC.
    """

    attrs = DeviceAttrs(
        log_ref="UM232H",
        param_widgets=QtWidgetCollection(
            led_widget=("ledUm232h", "QIcon", "main", True),
            description=("um232Description", "QLineEdit", "settings", False),
            bit_mode=("um232BitMode", "QLineEdit", "settings", False),
            timeout_ms=("um232Timeout", "QSpinBox", "settings", False),
            ltncy_tmr_val=("um232LatencyTimerVal", "QSpinBox", "settings", False),
            flow_ctrl=("um232FlowControl", "QLineEdit", "settings", False),
            tx_size=("um232TxSize", "QSpinBox", "settings", False),
            n_bytes=("um232NumBytes", "QSpinBox", "settings", False),
        ),
    )

    def __init__(self, app):
        super().__init__(
            self.attrs,
            app,
        )
        try:
            self.open_instrument()
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.init_data()
            self.purge()

    def close(self):
        """Doc."""

        self.close_instrument()

    async def read_TDC(self, async_read=False):
        """Doc."""

        if async_read:
            byte_array = await self.async_read()
        else:
            byte_array = self.read()
            await asyncio.sleep(TIMEOUT_INTERVAL)

        self.data += byte_array
        self.tot_bytes_read += len(byte_array)

    def init_data(self):
        """Doc."""

        self.data = []
        self.tot_bytes_read = 0

    def purge_buffers(self):
        """Doc."""

        self.purge()


class Scanners(BaseDevice, NIDAQmx, metaclass=DeviceCheckerMetaClass):
    """
    Scanners encompasses all analog focal point positioning devices
    (X: x_galvo, Y: y_galvo, Z: z_piezo)
    """

    # TODO: for better modularity and simplicity, create a seperate class for each galvo and the piezo, and have this class control all of them

    attrs = DeviceAttrs(
        log_ref="Scanners",
        param_widgets=QtWidgetCollection(
            led_widget=("ledScn", "QIcon", "main", True),
            ao_x_init_vltg=("xAOV", "QDoubleSpinBox", "main", False),
            ao_y_init_vltg=("yAOV", "QDoubleSpinBox", "main", False),
            ao_z_init_vltg=("zAOV", "QDoubleSpinBox", "main", False),
            x_origin=("xOrigin", "QDoubleSpinBox", "settings", False),
            y_origin=("yOrigin", "QDoubleSpinBox", "settings", False),
            z_origin=("zOrigin", "QDoubleSpinBox", "settings", False),
            x_um2v_const=("xConv", "QDoubleSpinBox", "settings", True),
            y_um2v_const=("yConv", "QDoubleSpinBox", "settings", True),
            z_um2v_const=("zConv", "QDoubleSpinBox", "settings", True),
            ai_x_addr=("AIXaddr", "QLineEdit", "settings", False),
            ai_y_addr=("AIYaddr", "QLineEdit", "settings", False),
            ai_z_addr=("AIZaddr", "QLineEdit", "settings", False),
            ai_laser_mon_addr=("AIlaserMonAddr", "QLineEdit", "settings", False),
            ai_clk_div=("AIclkDiv", "QSpinBox", "settings", False),
            ai_trg_src=("AItrigSrc", "QLineEdit", "settings", False),
            ao_x_addr=("AOXaddr", "QLineEdit", "settings", False),
            ao_y_addr=("AOYaddr", "QLineEdit", "settings", False),
            ao_z_addr=("AOZaddr", "QLineEdit", "settings", False),
            ao_int_x_addr=("AOXintAddr", "QLineEdit", "settings", False),
            ao_int_y_addr=("AOYintAddr", "QLineEdit", "settings", False),
            ao_int_z_addr=("AOZintAddr", "QLineEdit", "settings", False),
            ao_dig_trg_src=("AOdigTrigSrc", "QLineEdit", "settings", False),
            ao_trg_edge=("AOtriggerEdge", "QComboBox", "settings", False),
            ao_wf_type=("AOwfType", "QComboBox", "settings", False),
        ),
    )

    AXIS_INDEX = {"x": 0, "y": 1, "z": 2, "X": 0, "Y": 1, "Z": 2}
    AXES_TO_BOOL_TUPLE_DICT = {
        "X": (True, False, False),
        "Y": (False, True, False),
        "Z": (False, False, True),
        "XY": (True, True, False),
        "XZ": (True, False, True),
        "YZ": (False, True, True),
        "XYZ": (True, True, True),
    }
    X_AO_LIMITS = Limits(-5.0, 5.0, ("min_val", "max_val"))
    Y_AO_LIMITS = Limits(-5.0, 5.0, ("min_val", "max_val"))
    Z_AO_LIMITS = Limits(0.0, 10.0, ("min_val", "max_val"))
    AI_BUFFER_SIZE = int(1e4)

    ai_x_addr: str

    def __init__(self, app):
        super().__init__(
            self.attrs,
            app,
            task_types=("ai", "ao"),
        )
        RSE = ni_consts.TerminalConfiguration.RSE
        DIFF = ni_consts.TerminalConfiguration.DIFF
        self.ai_chan_specs = [
            {
                "physical_channel": getattr(self, f"ai_{axis}_addr"),
                "name_to_assign_to_channel": f"{axis}-{inst} AI",
                "min_val": -10.0,
                "max_val": 10.0,
                "terminal_config": RSE,
            }
            for axis, inst in zip("xyz", ("galvo", "galvo", "piezo"))
        ]
        self.ao_int_chan_specs = [
            {
                "physical_channel": getattr(self, f"ao_int_{axis}_addr"),
                "name_to_assign_to_channel": f"{axis}-{inst} internal AO",
                **getattr(self, f"{axis.upper()}_AO_LIMITS").as_dict(),
                "terminal_config": trm_cnfg,
            }
            for axis, trm_cnfg, inst in zip("xyz", (DIFF, DIFF, RSE), ("galvo", "galvo", "piezo"))
        ]
        self.ao_chan_specs = [
            {
                "physical_channel": getattr(self, f"ao_{axis}_addr"),
                "name_to_assign_to_channel": f"{axis}-{inst} AO",
                **getattr(self, f"{axis.upper()}_AO_LIMITS").as_dict(),
            }
            for axis, inst in zip("xyz", ("galvo", "galvo", "piezo"))
        ]
        self.origin = tuple(getattr(self, f"{ax}_origin") for ax in "xyz")
        self.ai_buffer: Union[list, deque]

        with suppress(DeviceError):
            self.start_continuous_read_task()

    @property
    def um_v_ratio(self):
        """Get this property from the GUI dynamically"""

        return tuple(getattr(self, f"{ax}_um2v_const").get() for ax in "xyz")

    @property
    def ai(self) -> Tuple:
        """Return current XYZ voltages (analogue input) as a 3-tuple"""

        return tuple(self.ai_buffer[-1][:3])

    @property
    def ao_int(self) -> Tuple:
        """Return current XYZ voltages (internal analogue output) as a 3-tuple"""

        try:
            return tuple(self.ai_buffer[-1][3:])
        except IndexError:
            # if buffer has yet to be filled, use GUI values
            return tuple(getattr(self._app_gui.main, f"{ax}AOVint").value() for ax in "xyz")

    @property
    def origin_disp_um(self) -> Tuple:
        """Return current displacement from origin in um as a 3-tuple"""

        return tuple(
            (axis_vltg - axis_org) * axis_ratio
            for axis_vltg, axis_ratio, axis_org in zip(
                self.ao_int,
                self.um_v_ratio,
                self.origin,
            )
        )

    def close(self):
        """Doc."""

        self.close_all_tasks()

    def start_continuous_read_task(self) -> None:
        """Doc."""

        try:
            self.close_tasks("ai")
            self.create_ai_task(
                name="Continuous AI",
                address=self.ai_x_addr,
                chan_specs=self.ai_chan_specs + self.ao_int_chan_specs,
                samp_clk_cnfg={
                    "rate": self.MIN_OUTPUT_RATE_Hz,
                    "sample_mode": ni_consts.AcquisitionType.CONTINUOUS,
                    "samps_per_chan": self.CONT_READ_BFFR_SZ,
                },
            )
            self.init_ai_buffer()
            self.start_tasks("ai")
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.toggle_led_and_switch(False)

    def start_scan_read_task(self, samp_clk_cnfg, timing_params) -> None:
        """Doc."""

        try:
            self.close_tasks("ai")
            self.create_ai_task(
                name="Continuous AI",
                address=self.ai_x_addr,
                chan_specs=self.ai_chan_specs + self.ao_int_chan_specs,
                samp_clk_cnfg=samp_clk_cnfg,
                timing_params=timing_params,
            )
            self.start_tasks("ai")
        except DaqError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)

    def start_write_task(
        self,
        ao_data: np.ndarray,
        type: str,
        samp_clk_cnfg_xy: dict = {},
        samp_clk_cnfg_z: dict = {},
        start=True,
    ) -> None:
        """Doc."""

        def smooth_start(
            axis: str, ao_chan_specs: list, final_pos: float, step_sz: float = 0.25
        ) -> None:
            """
            Get to the initial scan point smoothly (in as many steps as required  to do so, according to 'step_sz').
            The actual scan is assumed to be smooth. This just takes care of getting to the starting point.
            """

            try:
                init_pos = self.ao_int[self.AXIS_INDEX[axis]]
            except IndexError:
                init_pos = self.last_ao_int[self.AXIS_INDEX[axis]]

            total_dist = abs(final_pos - init_pos)
            n_steps = int(np.ceil(total_dist / step_sz))

            if n_steps < 2:  # one small step needs no smoothing
                return

            else:
                ao_data = np.linspace(init_pos, final_pos, n_steps)
                # move
                task_name = "Smooth AO Z"
                try:
                    self.close_tasks("ao")
                    ao_task = self.create_ao_task(
                        name=task_name,
                        chan_specs=ao_chan_specs,
                        samp_clk_cnfg={
                            "rate": self.MIN_OUTPUT_RATE_Hz,  # WHY? see CreateAOTask.vi
                            "samps_per_chan": n_steps,
                            "sample_mode": ni_consts.AcquisitionType.FINITE,
                        },
                    )
                    ao_data = self._limit_ao_data(ao_task, ao_data)
                    self.analog_write(task_name, ao_data, auto_start=False)
                    self.start_tasks("ao")
                    self.wait_for_task("ao", task_name)
                    self.close_tasks("ao")
                except Exception as exc:
                    err_hndlr(exc, sys._getframe(), locals(), dvc=self)

        axes_to_use = self.AXES_TO_BOOL_TUPLE_DICT[type]

        xy_chan_spcs = []
        z_chan_spcs = []
        ao_data_xy = np.empty(shape=(0,))
        ao_data_row_idx = 0
        for ax, is_ax_used, ax_chn_spcs in zip("XYZ", axes_to_use, self.ao_chan_specs):
            if is_ax_used:
                if ax in "XY":
                    xy_chan_spcs.append(ax_chn_spcs)
                    if ao_data_xy.size == 0:
                        # first concatenate the X/Y data to empty array to have 1D array
                        ao_data_xy = np.concatenate((ao_data_xy, ao_data[ao_data_row_idx]))
                    else:
                        # then, if XY scan, stack the Y data below the X data to have 2D array
                        ao_data_xy = np.vstack((ao_data_xy, ao_data[ao_data_row_idx]))
                    ao_data_row_idx += 1
                else:  # "Z"
                    z_chan_spcs.append(ax_chn_spcs)
                    ao_data_z = ao_data[ao_data_row_idx]

        # start smooth
        if z_chan_spcs:
            smooth_start(axis="z", ao_chan_specs=z_chan_spcs, final_pos=ao_data_z[0])

        try:
            self.close_tasks("ao")

            if xy_chan_spcs:
                xy_task_name = "AO XY"
                ao_task = self.create_ao_task(
                    name=xy_task_name,
                    chan_specs=xy_chan_spcs,
                    samp_clk_cnfg=samp_clk_cnfg_xy,
                )
                ao_data_xy = self._limit_ao_data(ao_task, ao_data_xy)
                ao_data_xy = self._diff_vltg_data(ao_data_xy)
                self.analog_write(xy_task_name, ao_data_xy)

            if z_chan_spcs:
                z_task_name = "AO Z"
                ao_task = self.create_ao_task(
                    name=z_task_name,
                    chan_specs=z_chan_spcs,
                    samp_clk_cnfg=samp_clk_cnfg_z,
                )
                ao_data_z = self._limit_ao_data(ao_task, ao_data_z)
                self.analog_write(z_task_name, ao_data_z)
                # TODO: perhaps floating z should be introduced here and not during pattern creation?
                # This is because there is no reason why the AOZ array should be the same length as the AOX/Y array -
                # this unnecessary requirement limits how slow the Z variation can be (should be very slow, and even out of sync with XY)

            if start is True:
                self.start_tasks("ao")

        except DaqError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)

        else:
            self.toggle_led_and_switch(True)

    def init_ai_buffer(self, type: str = "circular", size=None) -> None:
        """Doc."""

        with suppress(AttributeError, IndexError):
            # case ai_buffer not created yet, or just created and not populated yet
            self.last_ao_int = self.ao_int

        if type == "circular":
            self.ai_buffer = deque([], maxlen=size or self.AI_BUFFER_SIZE)
        elif type == "inf":
            self.ai_buffer = []
        else:
            raise ValueError("type parameter must be either 'standard' or 'inf'.")

    def fill_ai_buffer(
        self, task_name: str = "Continuous AI", n_samples=ni_consts.READ_ALL_AVAILABLE
    ) -> None:
        """Doc."""

        read_samples = self.analog_read(task_name, n_samples)
        read_samples = self._diff_to_rse(read_samples)
        self.ai_buffer.extend(read_samples)

    def _diff_to_rse(self, read_samples: np.ndarray) -> list:
        """Doc."""

        n_chans, n_samps = read_samples.shape
        conv_array = np.empty((n_chans - 2, n_samps), dtype=np.float)
        conv_array[:3, :] = read_samples[:3, :]
        conv_array[3, :] = (read_samples[3, :] - read_samples[4, :]) / 2
        conv_array[4, :] = (read_samples[5, :] - read_samples[6, :]) / 2
        conv_array[5, :] = read_samples[7, :]

        return conv_array.T.tolist()

    def _limit_ao_data(self, ao_task, ao_data: np.ndarray) -> np.ndarray:
        ao_min = ao_task.channels.ao_min
        ao_max = ao_task.channels.ao_max
        return np.clip(ao_data, ao_min, ao_max)

    def _diff_vltg_data(self, ao_data: np.ndarray) -> np.ndarray:
        """
        For each row in 'ao_data', add the negative of that row
        as a row right after it, e.g.:

        [[0.5, 0.7, -0.2], [0.1, 0., 0.]] ->
        [[0.5, 0.7, -0.2], [-0.5, -0.7, 0.2], [0.1, 0., 0.], [-0.1, 0., 0.]]
        """

        if ao_data.ndim == 2:
            # 2D array
            diff_ao_data = np.empty(
                shape=(ao_data.shape[0] * 2, ao_data.shape[1]), dtype=np.float64
            )
            n_rows = ao_data.shape[0]
            for row_idx in range(n_rows):
                diff_ao_data[row_idx * 2] = ao_data[row_idx]
                diff_ao_data[row_idx * 2 + 1] = -ao_data[row_idx]
        else:
            # 1D array
            diff_ao_data = np.empty(shape=(2, ao_data.size), dtype=np.float64)
            diff_ao_data[0, :] = ao_data
            diff_ao_data[1, :] = -ao_data
        return diff_ao_data

    def recalibrate_y_galvo(self, scan_params, ext_ai_buffer=None):
        """Doc."""

        # get XY analog input
        if ext_ai_buffer is None:
            ai_xy = np.array(self.ai_buffer).T[:2]
        else:
            ai_xy = np.array(ext_ai_buffer).T[:2]

        if scan_params["pattern"] == "circle":
            # "fit ellipse" to circular scan AI, to get ratio between the semi-major axes
            # as the scan is supposed to be circular, the ratio between the axes is the required y-calibration factor
            a = (ai_xy[0].max() - ai_xy[0].min()) / 2
            b = (ai_xy[1].max() - ai_xy[1].min()) / 2
            y_calib_factor = b / a

        elif scan_params["pattern"] == "angular":
            # create an "axes equal" angular scan (x_um_v for X and Y)
            x_um_v, _, z_um_v = self.um_v_ratio
            ao_buffer, _ = ScanPatternAO(
                "angular",
                (x_um_v, x_um_v, z_um_v),
                (0, 0, 0),
                scan_params,
            ).calculate_pattern()

            # get the calibration by requiring the correct ratio
            dist_ao_xy = ao_buffer.max(axis=1) - ao_buffer.min(axis=1)
            dist_ai_xy = ai_xy.max(axis=1) - ai_xy.min(axis=1)
            xy_ai_ao_ratio = dist_ai_xy / dist_ao_xy
            y_calib_factor = xy_ai_ao_ratio[1] / xy_ai_ao_ratio[0]

        _, current_y_um2v, _ = self.um_v_ratio
        new_y_um2v = current_y_um2v * y_calib_factor
        rel_change = abs(new_y_um2v - current_y_um2v) / current_y_um2v
        if rel_change > 0.025:
            self.y_um2v_const.set(new_y_um2v)
            logging.info(f"Y-galvo calibration changed ({current_y_um2v:.2f} -> {new_y_um2v:.2f}).")
            return True
        else:
            return False


class PhotonCounter(BaseDevice, NIDAQmx, metaclass=DeviceCheckerMetaClass):
    """
    Represents the DAQ card which counts the green
    fluorescence photons coming from the detector.
    """

    attrs = DeviceAttrs(
        log_ref="Photon Counter",
        param_widgets=QtWidgetCollection(
            led_widget=("ledCounter", "QIcon", "main", True),
            pxl_clk=("counterPixelClockAddress", "QLineEdit", "settings", False),
            pxl_clk_output=("pixelClockCounterIntOutputAddress", "QLineEdit", "settings", False),
            trggr=("counterTriggerAddress", "QLineEdit", "settings", False),
            trggr_armstart_digedge=(
                "counterTriggerArmStartDigEdgeSrc",
                "QLineEdit",
                "settings",
                False,
            ),
            trggr_edge=("counterTriggerEdge", "QComboBox", "settings", False),
            address=("counterAddress", "QLineEdit", "settings", False),
            CI_cnt_edges_term=("counterCIcountEdgesTerm", "QLineEdit", "settings", False),
            CI_dup_prvnt=("counterCIdupCountPrevention", "QCheckBox", "settings", False),
        ),
        synced_dvc_attrs=[("scanners_ai_tasks", "devices.scanners.tasks.ai")],
    )

    CI_BUFFER_SIZE = int(1e4)

    CI_cnt_edges_term: str

    def __init__(self, app):
        super().__init__(
            self.attrs,
            app,
            task_types=("ci",),
        )

        try:
            cont_ai_task = [
                task for task in self.scanners_ai_tasks if (task.name == "Continuous AI")
            ][0]
            self.ai_cont_rate = cont_ai_task.timing.samp_clk_rate
            self.ai_cont_src = cont_ai_task.timing.samp_clk_term
        except IndexError:
            exc = DeviceError(
                f"{self.log_ref} can't be synced because scanners failed to Initialize"
            )
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.cont_read_buffer = np.zeros(shape=(self.CONT_READ_BFFR_SZ,), dtype=np.uint32)
            self.last_avg_time = time.perf_counter()
            self.num_reads_since_avg = 0
            self.ci_chan_specs = {
                "name_to_assign_to_channel": "photon counter",
                "counter": self.address,
                "edge": ni_consts.Edge.RISING,
                "initial_count": 0,
                "count_direction": ni_consts.CountDirection.COUNT_UP,
            }

            with suppress(DeviceError):
                self.start_continuous_read_task()
                self.toggle_led_and_switch(True)

    def close(self):
        """Doc."""

        self.close_all_tasks()
        self.toggle_led_and_switch(False)

    def start_continuous_read_task(self) -> None:
        """Doc."""

        try:
            self.close_tasks("ci")
            self.create_ci_task(
                name="Continuous CI",
                chan_specs=self.ci_chan_specs,
                chan_xtra_params={"ci_count_edges_term": self.CI_cnt_edges_term},
                samp_clk_cnfg={
                    "rate": self.ai_cont_rate,
                    "source": self.ai_cont_src,
                    "sample_mode": ni_consts.AcquisitionType.CONTINUOUS,
                    "samps_per_chan": self.CONT_READ_BFFR_SZ,
                },
            )
            self.init_ci_buffer()
            self.start_tasks("ci")
        except DaqError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)

    def start_scan_read_task(self, samp_clk_cnfg, timing_params) -> None:
        """Doc."""

        try:
            self.close_tasks("ci")
            self.create_ci_task(
                name="Scan CI",
                chan_specs=self.ci_chan_specs,
                chan_xtra_params={
                    "ci_count_edges_term": self.CI_cnt_edges_term,
                    "ci_data_xfer_mech": ni_consts.DataTransferActiveTransferMode.DMA,
                },
                samp_clk_cnfg=samp_clk_cnfg,
                timing_params=timing_params,
            )
            self.start_tasks("ci")
        except DaqError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)

    def fill_ci_buffer(self, n_samples=ni_consts.READ_ALL_AVAILABLE):
        """Doc."""

        num_samps_read = self.counter_stream_read(self.cont_read_buffer)
        self.ci_buffer.extend(self.cont_read_buffer[:num_samps_read])
        self.num_reads_since_avg += num_samps_read

    def average_counts(self, interval_s: float, rate=None) -> None:
        """Doc."""

        rate = rate or self.tasks.ci[-1].timing.samp_clk_rate

        n_reads = int(np.ceil(interval_s * rate))

        if len(self.ci_buffer) > n_reads:
            self.avg_cnt_rate_khz = (
                (self.ci_buffer[-1] - self.ci_buffer[-(n_reads + 1)]) / interval_s * 1e-3
            )
        else:
            # if buffer is too short for the requested interval, average over whole buffer
            interval_s = len(self.ci_buffer) * (1 / rate)
            with suppress(IndexError):
                # IndexError - buffer is empty, keep last value
                self.avg_cnt_rate_khz = (self.ci_buffer[-1] - self.ci_buffer[0]) / interval_s * 1e-3

    #        # TESTESTEST
    #        now = datetime.datetime.now()
    #        print(f"{now.time()} - counts since last read: {(self.ci_buffer[-1] - self.ci_buffer[0])}, sum: {sum(self.ci_buffer)}, rate: {self.avg_cnt_rate_khz}")
    #        # /TESTESTEST

    def init_ci_buffer(self, type: str = "circular", size=None) -> None:
        """Doc."""

        self.ci_buffer: Union[list, deque]

        if type == "circular":
            self.ci_buffer = deque([], maxlen=size or self.CI_BUFFER_SIZE)
        elif type == "inf":
            self.ci_buffer = []
        else:
            raise ValueError("type parameter must be either 'circular' or 'inf'.")


class PixelClock(BaseDevice, NIDAQmx, metaclass=DeviceCheckerMetaClass):
    """
    The pixel clock is fed to the DAQ board from the FPGA.
    Base frequency is 4 MHz. Used for scans, where it is useful to
    have divisible frequencies for both the laser pulses and AI/AO.
    """

    attrs = DeviceAttrs(
        log_ref="Pixel Clock",
        param_widgets=QtWidgetCollection(
            led_widget=("ledPxlClk", "QIcon", "main", True),
            low_ticks=("pixelClockLowTicks", "QSpinBox", "settings", False),
            high_ticks=("pixelClockHighTicks", "QSpinBox", "settings", False),
            cntr_addr=("pixelClockCounterAddress", "QLineEdit", "settings", False),
            tick_src=("pixelClockSrcOfTicks", "QLineEdit", "settings", False),
            out_term=("pixelClockOutput", "QLineEdit", "settings", False),
            out_ext_term=("pixelClockOutputExt", "QLineEdit", "settings", False),
            freq_MHz=("pixelClockFreq", "QSpinBox", "settings", False),
        ),
    )

    cntr_addr: str
    tick_src: str
    low_ticks: str
    high_ticks: str

    def __init__(self, app):
        super().__init__(
            self.attrs,
            app,
            task_types=("co",),
        )

        with suppress(DeviceError):
            self.toggle(False)

    def toggle(self, is_being_switched_on):
        """Doc."""

        try:
            if is_being_switched_on:
                self._start_co_clock_sync()
            else:
                self.close_all_tasks()
        except DaqError:
            exc = IOError(
                f"NI device address ({self.address}) is wrong, or data acquisition board is unplugged"
            )
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.toggle_led_and_switch(is_being_switched_on)
            self.is_on = is_being_switched_on

    def _start_co_clock_sync(self) -> None:
        """Doc."""

        task_name = "Pixel Clock CO"

        self.close_tasks("co")
        self.create_co_task(
            name=task_name,
            chan_spec={
                "name_to_assign_to_channel": "pixel clock",
                "counter": self.cntr_addr,
                "source_terminal": self.tick_src,
                "low_ticks": self.low_ticks,
                "high_ticks": self.high_ticks,
            },
            clk_cnfg={"sample_mode": ni_consts.AcquisitionType.CONTINUOUS},
        )
        self.start_tasks("co")


class ExcitationLaser(SimpleDODevice):
    """Controls excitation laser"""

    attrs = DeviceAttrs(
        log_ref="Excitation Laser",
        led_color="blue",
        param_widgets=QtWidgetCollection(
            led_widget=("ledExc", "QIcon", "main", True),
            switch_widget=("excOnButton", "QIcon", "main", True),
            model=("excMod", "QLineEdit", "settings", False),
            trg_src=("excTriggerSrc", "QComboBox", "settings", False),
            ext_trg_addr=("excTriggerExtAddr", "QLineEdit", "settings", False),
            int_trg_addr=("excTriggerIntAddr", "QLineEdit", "settings", False),
            address=("excAddr", "QLineEdit", "settings", False),
            off_timer_min=("excIdleTimer", "QSpinBox", "settings", False),
        ),
    )

    def __init__(self, app):
        super().__init__(self.attrs, app)


class DepletionLaser(BaseDevice, PyVISA, metaclass=DeviceCheckerMetaClass):
    """Control depletion laser through pyVISA"""

    attrs = DeviceAttrs(
        log_ref="Depletion Laser",
        led_color="orange",
        param_widgets=QtWidgetCollection(
            led_widget=("ledDep", "QIcon", "main", True),
            switch_widget=("depEmissionOn", "QIcon", "main", True),
            hours_of_operation_widget=("depTimeOfOperation", "QSpinBox", "main", True),
            model_query=("depModelQuery", "QLineEdit", "settings", False),
            off_timer_min=("depIdleTimer", "QSpinBox", "settings", False),
        ),
    )

    update_interval_s = 0.5
    MIN_SHG_TEMP_C = 45  # Celsius # was 53 for old laser # TODO: move to settings
    power_limits_mW = Limits(100, 1000)
    current_limits_mA = Limits(0, 6000)

    def __init__(self, app):

        super().__init__(
            self.attrs,
            app,
            read_termination="\r",
            write_termination="\r",
        )
        self.address = None  # found automatically
        self.is_on = None
        self.is_emission_on = None
        self.turn_on_time = None
        self.time_of_operation_hr = None

        try:
            self.toggle(True, should_change_icons=False)
            if self.is_on:
                self.set_current(1500)
        except DeviceError:
            self.mode = None

    def toggle(self, is_being_switched_on, **kwargs):
        """Doc."""

        try:
            if is_being_switched_on:
                self.open_instrument(model_query=self.model_query)
                self.laser_toggle(False)
            else:
                if self.is_on is True:
                    self.laser_toggle(False)
                self.close_instrument()
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.toggle_led_and_switch(is_being_switched_on, **kwargs)
            self.is_on = is_being_switched_on

    def laser_toggle(self, is_being_switched_on):
        """Doc."""

        cmnd = f"setLDenable {int(is_being_switched_on)}"
        try:
            self.write(cmnd)
        except Exception as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.is_emission_on = is_being_switched_on
            self.change_icons("on" if is_being_switched_on else "off")
            self.turn_on_time = time.perf_counter() if is_being_switched_on else None

    def get_prop(self, prop):
        """Doc."""

        prop_cmnd_dict = {
            "temp": "SHGtemp",
            "curr": "LDcurrent 1",
            "pow": "power 0",
            "on_time": "GETTIMEOP",
        }
        cmnd = prop_cmnd_dict[prop]

        try:
            response = self.query(cmnd)
            try:
                number, *_ = generate_numbers_from_string(response)
            except ValueError:
                return 0
            else:
                return number
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)

    def set_power(self, value_mW):
        """Doc."""

        # check that value is within range
        if value_mW in self.power_limits_mW:
            # change the mode to power
            cmnd = "powerenable 1"
            self.write(cmnd)
            self.mode = "power"
            # then set the power
            cmnd = f"setpower 0 {value_mW}"
            self.write(cmnd)
        else:
            ErrorDialog(custom_txt=f"Power out of range {self.power_limits_mW}").display()

    def set_current(self, value_mA):
        """Doc."""

        # check that value is within range
        if value_mA in self.current_limits_mA:
            # change the mode to current
            cmnd = "powerenable 0"
            self.write(cmnd)
            self.mode = "current"
            # then set the current
            cmnd = f"setLDcur 1 {value_mA}"
            self.write(cmnd)
        else:
            ErrorDialog(custom_txt=f"Current out of range {self.current_limits_mA}").display()


class Shutter(SimpleDODevice):
    """Controls depletion laser external shutter"""

    attrs = DeviceAttrs(
        log_ref="Shutter",
        param_widgets=QtWidgetCollection(
            led_widget=("ledShutter", "QIcon", "main", True),
            switch_widget=("depShutterOn", "QIcon", "main", True),
            address=("depShutterAddr", "QLineEdit", "settings", False),
        ),
    )

    def __init__(self, app):
        super().__init__(self.attrs, app)


class StepperStage(BaseDevice, PyVISA, metaclass=DeviceCheckerMetaClass):
    """Control stepper stage through Arduino chip using PyVISA."""

    attrs = DeviceAttrs(
        log_ref="Stage",
        param_widgets=QtWidgetCollection(
            led_widget=("ledStage", "QIcon", "main", True),
            switch_widget=("stageOn", "QIcon", "main", True),
            _x_pos=("stageX", "QSpinBox", "main", True),
            _y_pos=("stageY", "QSpinBox", "main", True),
            address=("arduinoAddr", "QLineEdit", "settings", False),
            _steps_per_um=("stepperStageStepsPerUm", "QDoubleSpinBox", "settings", True),
            _steps_per_sample_droplet=(
                "stepperStageStepsPerSampleDrop",
                "QSpinBox",
                "settings",
                True,
            ),
        ),
    )

    _x_pos: QtWidgetAccess
    _y_pos: QtWidgetAccess
    # TODO: LIMITS should be in (stage) settings. Also, the distance in steps (radial), not x/y, should be limited.
    LIMITS = Limits(-6000, 6000)
    LAST_POS_FILEPATH = Path("last_stage_position.pkl")

    def __init__(self, app):
        super().__init__(self.attrs, app)

        with suppress(DeviceError):
            self.toggle(True)
            self.toggle(False)

        self.is_moving = False
        # backlash bookkeeping, per axis (x, y): the direction of the last motion and how
        # many steps the stage has gone in that direction since it last reversed. This is
        # mechanical state, so it survives switching the stage off and on; it is unknown
        # (None) only until the first move after the program starts.
        self.run_direction = [None, None]
        self.run_length = [0, 0]
        try:
            self.curr_pos = Vector(*load_object(self.LAST_POS_FILEPATH), "steps")
        except FileNotFoundError:
            print(
                f"{self.log_ref}: Last position file {self.LAST_POS_FILEPATH} not found! Setting current location as origin."
            )
            self.set_origin()
        self.last_pos = None

    @property
    def curr_pos(self):
        return Vector(self._x_pos.get(), self._y_pos.get(), "steps")

    @curr_pos.setter
    def curr_pos(self, vec: Vector):
        self._x_pos.set(vec.x)
        self._y_pos.set(vec.y)

    @property
    def steps_per_um(self):
        return self._steps_per_um.get()

    @property
    def steps_per_sample_droplet(self):
        return self._steps_per_sample_droplet.get()

    def toggle(self, is_being_switched_on: bool):
        """Doc."""

        try:
            self.open_instrument() if is_being_switched_on else self.close_instrument()
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            self.toggle_led_and_switch(is_being_switched_on)
            self.is_on = is_being_switched_on
            # write an initial command so that the next one would work (bug in Arduino code, I guess)
            if self.is_on:
                self.write("my 1")  # fake move
                time.sleep(0.1)  # needed for command to digest correctly
                self.write("ryx ")  # release
                # the 'fake' move is one real step in +y as far as backlash is concerned
                with suppress(AttributeError):  # not yet set during __init__
                    self._record_run(1, 1)

    def _record_run(self, axis: int, steps: int) -> None:
        """Keep track of the direction of motion along one axis, for backlash."""

        if not steps:
            return
        direction = 1 if steps > 0 else -1
        if self.run_direction[axis] == direction:
            self.run_length[axis] += abs(steps)
        else:
            self.run_direction[axis] = direction
            self.run_length[axis] = abs(steps)

    def backlash_taken_up(self, approach_sign, backlash_steps: int) -> List[bool]:
        """
        Per axis: is the backlash taken up in the approach direction, i.e. did the stage
        last move that way, by at least the backlash, since it last reversed?
        """

        return [
            self.run_direction[axis] == int(np.sign(approach_sign[axis]))
            and self.run_length[axis] >= backlash_steps
            for axis in (0, 1)
        ]

    async def move(self, vec: Vector, relative=True) -> None:
        """
        Move the stage to a new position, given by an input vector.
        If relative=False, the position vector will be treated as if moved to to from the origin (0, 0)
        """

        # convert um to steps if needed
        if vec.units != "steps":
            if vec.units == "um":
                vec *= self.steps_per_um
                vec = round(vec)
                vec.units = "steps"
            else:
                raise ValueError(f"Can only convert from microns to steps! ({vec.units})")

        attempts_left = 10
        while attempts_left:
            if not self.is_moving:
                self._app_gui.main.stageButtonsGroup.setEnabled(
                    False
                )  # TODO: this should be a widget belonging to self
                if not relative:  # convert absolute to relative
                    vec = vec - self.curr_pos
                if all(self.LIMITS.valid_indices(self.curr_pos + vec)):
                    # X first
                    if vec.x:
                        #                    self.is_moving = True
                        self.write(f"mx {vec.x}")
                        logging.debug(
                            f"{self.log_ref} moved {abs(vec.x)} steps {('RIGHT' if vec.x < 0 else 'LEFT')}"
                        )
                        # TODO: the sleep factor should go in the settings
                        await asyncio.sleep(0.2 + abs(vec.x / 750))  # wait while moving

                    # then Y
                    if vec.y:
                        self.is_moving = True
                        self.write(f"my {vec.y}")
                        logging.debug(
                            f"{self.log_ref} moved {abs(vec.y)} steps {('DOWN' if vec.x < 0 else 'UP')}"
                        )
                        # TODO: the sleep factor should go in the settings
                        await asyncio.sleep(0.2 + abs(vec.y / 750))  # wait while moving

                    self.write("ryx ")  # release
                    self.last_pos = self.curr_pos  # keep last position
                    self.curr_pos += vec  # keep current position
                    self._record_run(0, int(vec.x))
                    self._record_run(1, int(vec.y))

                    # keep last position in file
                    save_object(self.curr_pos, self.LAST_POS_FILEPATH)

                    self.is_moving = False
                    self._app_gui.main.stageButtonsGroup.setEnabled(
                        True
                    )  # TODO: this should be a widget belonging to self
                    break

                # out of limits
                else:
                    logging.info(
                        f"{self.log_ref}: new position {self.curr_pos + vec} is off-limits {self.LIMITS}!"
                    )
                break

            # already in motion - wait a bit before retrying
            else:
                await asyncio.sleep(0.3)
                attempts_left -= 1

        if not attempts_left:
            logging.info(
                f"{self.log_ref} is already in motion! This should not occur! Setting as 'not moving'..."
            )
            self.is_moving = False

    def set_origin(self) -> None:
        """Set current position as the new origin"""

        self.last_pos = -self.curr_pos  # keep last position
        self.curr_pos = Vector(0, 0, "steps")
        save_object(self.curr_pos, self.LAST_POS_FILEPATH)

    async def move_to_last_pos(self) -> None:
        """
        Move to the last position before the current one.
        Can be used e.g. to move back-and-forth between
        two positions, undo a bad move, or go somewhere to check
        then return.
        """

        await self.move(self.last_pos, relative=False)


class BaseCamera:
    """Doc."""

    # NOTE: this are for mypy to be silent. what's needed here is an ABC.
    display: QtWidgetAccess
    open_instrument: Callable
    close_instrument: Callable
    get_latest_frame: Callable
    capture_image: Callable
    toggle_video_mode: Callable
    set_parameter: Callable

    toggle_led_and_switch: Callable

    DEFAULT_PARAM_DICT: dict

    # a dark core deeper than this (as a fraction of the peak) is accepted as a real hole;
    # a Gaussian beam with no vortex plate in it gives ~0.5-1.0 and is rejected
    MAX_HOLE_DEPTH = 0.5

    # 'Ring Balance': the azimuthal harmonics are averaged over about this many frames
    # (an exponential running average), so the read-out is steady but still follows a
    # turn of the plate's micrometer within a second or so at ~15 frames/s
    RING_AVERAGE_FRAMES = 8
    # the outline drawn around the donut exaggerates the ring's unevenness this many
    # times, so that a few percent is visible
    RING_OUTLINE_GAIN = 3.0

    # How many nanometres in the SAMPLE one camera pixel corresponds to, for the live
    # offset read-out. Only meaningful for a camera that reports beam ANGLE, i.e. one
    # sitting at the focal plane of a lens in the collimated beam: there a tilt theta
    # gives f_lens*theta at the camera and f_obj*theta at the sample, so
    #     nm per px = pixel size * f_obj / f_lens
    # e.g. 3.6 um * (180/63 mm) / 500 mm = 20.6 nm. Leave None to report pixels only.
    SAMPLE_NM_PER_PX = None

    def __init__(self, *args):
        # TODO: Get these from the widgets during initialization!
        self.is_in_video_mode = False
        self.is_in_grayscale_mode = True
        self.is_in_transposed_mode = False
        self.should_get_diameter = False
        self.should_find_hole = False
        self.should_balance_ring = False
        self._ring = None  # running state of 'Ring Balance'
        self.is_fetching_frame = False  # guards against piling up frame requests
        self.is_auto_exposure_on = False
        self.last_snapshot = np.zeros((100, 100))

        with suppress(DeviceError):
            self.open()
            self.update_parameter_ranges()

    def open(self) -> None:
        """Doc."""

        try:
            self.open_instrument()
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)

    def close(self) -> None:
        """Doc."""

        self.close_instrument()

    async def get_image(self, should_display=True) -> None:
        """
        Fetch one frame and (optionally) display it.

        The timeout loop asks for a frame every GUI_UPDATE_INTERVAL, which is shorter
        than a frame takes at a long exposure - and fetching plus converting, fitting and
        redrawing a frame is not cheap. Without this guard the requests pile up as tasks
        that all run in the same event loop, the loop saturates, and the whole GUI stops
        responding. So a request made while one is still in flight is simply dropped.
        """

        if self.is_fetching_frame:
            return
        self.is_fetching_frame = True
        try:
            await self._get_image(should_display)
        finally:
            self.is_fetching_frame = False

    async def _get_image(self, should_display=True) -> None:
        """Doc."""

        try:
            if self.is_in_video_mode:
                img = await self.get_latest_frame()  # fast (~0.3 ms)
            else:
                img = self.capture_image()  # slow (~70 ms)
                if inspect.isawaitable(img):  # the uc480 one runs on the camera's worker
                    img = await img
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
        else:
            if self.is_in_transposed_mode:
                img = img.transpose(1, 0, 2)
            self.last_snapshot = img

            if should_display:
                self._display_img(img)

    def _display_img(self, img=None) -> None:
        """Doc."""

        if img is not None:
            img_arr = img

            if self.is_in_grayscale_mode:
                # grey = the brightest colour channel of each pixel, not the usual
                # 0.30 R + 0.59 G + 0.11 B: with that mix a beam that clips one channel
                # (the 485 nm excitation fills blue, the 592 nm depletion red) still
                # shows well below 255 - a saturated blue pixel came out as ~40 - and the
                # fits saw the beam diluted. With the brightest channel, 255 on the
                # display means saturated, and each beam is fitted on its own channel.
                img_arr = self._as_grayscale_array(img_arr).astype(np.uint8)

            # display in GUI
            self.display.obj.nm_per_px = self.SAMPLE_NM_PER_PX
            self.display.obj.display_image(img_arr, cursor=True)
            self._show_brightest_pixel(img)

            if self.should_get_diameter:
                self.get_and_display_beam_width(img_arr)

            if self.should_find_hole:
                self.find_and_display_hole_center(img_arr)

            if self.should_balance_ring:
                self.measure_and_display_ring_balance(img_arr)

    def _show_brightest_pixel(self, img) -> None:
        """
        Write the frame's brightest pixel value in a corner of the display, and paint
        saturated pixels red. The display stretches every frame to its own range, so a
        saturated beam looks no different from a dim one - and a saturated ring flattens
        the hole and ring measurements. Uses the raw frame (all colour channels).
        """

        try:
            ax = self.display.obj.axes[0]
        except (AttributeError, IndexError):
            return
        arr = np.asarray(img)
        full_scale = np.iinfo(arr.dtype).max if np.issubdtype(arr.dtype, np.integer) else None
        peak = arr.max()
        # a colour frame can saturate in one channel only (the 592 nm depletion fills the
        # red one) while its grey level - what is displayed and fitted - stays well below
        # full scale, so each channel is reported
        if arr.ndim == 3 and arr.shape[2] == 3:
            peak_text = "R {} G {} B {}".format(*(int(v) for v in arr.reshape(-1, 3).max(axis=0)))
        else:
            peak_text = f"{peak}"
        saturated = (arr >= full_scale) if full_scale is not None else None
        if saturated is not None and saturated.ndim == 3:
            saturated = saturated.any(axis=2)
        n_saturated = int(saturated.sum()) if saturated is not None else 0

        if n_saturated:
            # red over the saturated pixels, drawn only over their bounding box
            rows, cols = np.nonzero(saturated)
            r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
            overlay = np.zeros((r1 - r0, c1 - c0, 4))
            overlay[saturated[r0:r1, c0:c1]] = (1.0, 0.0, 0.0, 0.9)
            ax.imshow(
                overlay,
                extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5),
                interpolation="none",
                zorder=3,
            )
            label = f"SATURATED: {n_saturated} px  (max {peak_text})"
            color = "red"
        else:
            label = f"max {peak_text}" + (f"  (of {full_scale})" if full_scale is not None else "")
            color = "yellow" if full_scale is not None and peak > 0.9 * full_scale else "white"
        ax.text(
            0.98,
            0.02,
            label,
            transform=ax.transAxes,
            color=color,
            fontsize=11,
            weight="bold",
            va="bottom",
            ha="right",
            bbox=dict(facecolor="black", alpha=0.5, edgecolor="none", pad=2),
        )

    def toggle_video(self, should_turn_on: bool, keep_off=False, **kwargs) -> bool:
        """Doc."""

        if keep_off:
            should_turn_on = False

        try:
            self.toggle_video_mode(should_turn_on, **kwargs)
            self.toggle_led_and_switch(should_turn_on)
            self.is_in_video_mode = should_turn_on
            return should_turn_on
        except IOError as exc:
            err_hndlr(exc, sys._getframe(), locals(), dvc=self)
            return not should_turn_on

    def set_parameters(self, param_dict: dict = None) -> None:
        """Set pixel_clock, framerate and exposure"""

        # fallback to default
        param_dict = param_dict or self.DEFAULT_PARAM_DICT

        for name, value in param_dict.items():
            self.set_parameter(name, value)

    def restart(self) -> bool:
        """
        Close and re-open the camera without restarting the program.

        This also clears a latched device error. Once err_hndlr() has recorded one, the
        LED turns red and the video switch is disabled and nothing clears them, so a
        camera that has recovered by itself still cannot be switched back on - which is
        why a frozen camera has meant quitting the program. Replugging the USB cable on
        its own does not help either, because the old handle is still held here; press
        this afterwards (or instead).
        """

        logging.info(f"Restarting {self.log_ref} ...")

        # stop the frame loop before touching the handle
        was_in_video_mode = self.is_in_video_mode
        self.is_in_video_mode = False
        self.is_fetching_frame = False
        self.is_waiting_for_frame = False
        with suppress(Exception):
            self.toggle_video_mode(False)
        with suppress(Exception):
            # the handle is usually already dead by this point - that is the normal case
            self.close_instrument()

        # a fresh driver worker: if a call got stuck in the old one, it is abandoned there
        # (closing the old handle would only get stuck as well)
        if hasattr(self, "reset_camera_worker"):
            self.reset_camera_worker()

        # release the latch, so the device is allowed to work again
        self.error_dict = None
        with suppress(AttributeError):
            self.error_display.set("")

        try:
            self.open_instrument()
        except Exception as exc:
            err_hndlr(
                IOError(f"{self.log_ref} did not come back [{exc}]"),
                sys._getframe(),
                locals(),
                dvc=self,
            )
            return False

        with suppress(Exception):
            self.update_parameter_ranges()
            self.set_parameters()
        self.enable_switch()
        self.change_icons("off")
        logging.info(
            f"{self.log_ref} restarted."
            + (" Video was on - switch it back on." if was_in_video_mode else "")
        )
        return True

    def _as_grayscale_array(self, img_arr) -> np.ndarray:
        """
        Return the frame as a 2D float array, whatever the camera mode: for a colour
        frame, the brightest channel of each pixel (see _display_img for why).
        """

        arr = np.asarray(img_arr)
        if arr.ndim == 3:
            arr = arr[..., :3].max(axis=2)
        return arr.astype(float)

    def find_and_display_hole_center(self, img_arr):
        """
        Locate the dark core (hole) of a vortex/depletion beam and put the live
        crosshair on it. Unlike the Gaussian fit this works for a donut, where the
        centre of the beam is its darkest point rather than its brightest.
        """

        try:
            res = find_dark_core(self._as_grayscale_array(img_arr))
        except FitError as exc:
            logging.debug(f"{self.log_ref}: Dark core not found! [{exc}]")
            return

        if res["core_depth"] > self.MAX_HOLE_DEPTH:
            logging.debug(
                f"{self.log_ref}: no clear dark core "
                f"(darkest point is {100 * res['core_depth']:.0f} % of the peak) - "
                "is the vortex plate in the beam, and is the image unsaturated?"
            )
            return

        x_core, y_core = res["core"]
        logging.debug(
            f"{self.log_ref}: dark core at ({x_core:.1f}, {y_core:.1f}) px, "
            f"{res['offset_px']:.1f} px from the beam centroid "
            f"({100 * res['offset_px'] / max(res['beam_radius'], 1e-9):.1f} % of the beam radius), "
            f"core depth {100 * res['core_depth']:.1f} % of peak"
        )

        cursor = self.display.obj.axes[0].cursor
        cursor.move_to_pos((x_core, y_core))

        # if a reference crosshair is remembered, report the residual misalignment
        if getattr(cursor, "ref_pos", None) is not None:
            x_ref, y_ref = cursor.ref_pos
            logging.debug(
                f"{self.log_ref}: dark core is "
                f"({x_core - x_ref:+.1f}, {y_core - y_ref:+.1f}) px from the remembered centre"
            )

    def set_waypoint(self, pos) -> None:
        """
        Show (or, with pos=None, remove) the beam walk waypoint crosshair - the point
        this beam should be steered to with the first mirror.
        """

        try:
            cursor = self.display.obj.axes[0].cursor
        except (AttributeError, IndexError):
            logging.debug(f"{self.log_ref}: no image displayed yet - cannot show a waypoint")
            return

        if pos is None:
            cursor.clear_waypoint()
            self.display.obj.waypoint_pos = None
            logging.debug(f"{self.log_ref}: waypoint cleared")
        else:
            cursor.draw_waypoint((float(pos[0]), float(pos[1])))
            self.display.obj.waypoint_pos = cursor.waypoint_pos
            logging.debug(f"{self.log_ref}: waypoint at ({pos[0]:.1f}, {pos[1]:.1f}) px")

    def mark_reference(self, should_mark: bool) -> None:
        """
        Remember (or forget) the crosshair's current position as the reference beam -
        normally the excitation beam's centre. It is drawn in a second colour and stays
        put while the other beam's live crosshair is moved onto it.
        """

        try:
            cursor = self.display.obj.axes[0].cursor
        except (AttributeError, IndexError):
            logging.debug(f"{self.log_ref}: no image displayed yet - nothing to remember")
            return

        if should_mark:
            cursor.draw_reference(cursor.pos)
            self.display.obj.ref_pos = cursor.pos
            logging.debug(
                f"{self.log_ref}: reference centre remembered at "
                f"({cursor.pos[0]:.1f}, {cursor.pos[1]:.1f}) px"
            )
        else:
            cursor.clear_reference()
            self.display.obj.ref_pos = None
            logging.debug(f"{self.log_ref}: reference centre cleared")

    def reset_ring_balance(self) -> None:
        """Forget the running average and the best value (on switching 'Ring Balance' on)."""

        self._ring = None

    def measure_and_display_ring_balance(self, img_arr) -> None:
        """
        Show how evenly the light is spread around the donut's dark core - for centring
        the vortex plate on the beam by making the far-field ring uniform.

        Draws, around the donut, its brightness against angle as an outline (exaggerated
        RING_OUTLINE_GAIN times; a dashed circle marks a perfectly even ring) and writes
        the imbalance - the first azimuthal harmonic, i.e. one side brighter than the
        other, which is what a decentred plate does - and the two-fold part (two lobes,
        i.e. astigmatism, which the plate cannot fix). Both are running averages over
        ~RING_AVERAGE_FRAMES frames, and the best imbalance since switching on is kept,
        so the micrometer can be turned through the minimum and brought back to it.
        """

        state = self._ring
        try:
            if state is None:
                res = ring_balance(self._as_grayscale_array(img_arr))
            else:
                res = ring_balance(
                    self._as_grayscale_array(img_arr),
                    near=state["core"],
                    ring_radius=state["ring_radius"],
                )
        except FitError as exc:
            logging.debug(f"{self.log_ref}: ring balance - no donut found [{exc}]")
            self._ring = None  # look over the whole frame next time
            return

        alpha = 1.0 / max(self.RING_AVERAGE_FRAMES, 1)
        harmonics = res["harmonics"]
        moved = state is not None and np.hypot(
            res["core"][0] - state["core"][0], res["core"][1] - state["core"][1]
        ) > max(res["ring_radius"], 3.0)
        if state is None or moved:  # (re)start the average - the beam jumped
            state = dict(
                harmonics=dict(harmonics),
                best=None if state is None else state["best"],
                n_frames=0,
            )
        else:
            for m, c in harmonics.items():
                state["harmonics"][m] += alpha * (c - state["harmonics"][m])
        state["core"] = res["core"]
        state["ring_radius"] = res["ring_radius"]
        state["n_frames"] += 1
        avg = state["harmonics"]
        imbalance = 2 * abs(avg[1])
        bright_deg = float(np.degrees(np.angle(avg[1])))
        two_fold = 2 * abs(avg[2])
        # the best value counts only once the average has settled
        if state["n_frames"] >= self.RING_AVERAGE_FRAMES and (
            state["best"] is None or imbalance < state["best"]
        ):
            state["best"] = imbalance
        self._ring = state

        try:
            ax = self.display.obj.axes[0]
        except (AttributeError, IndexError):
            return
        x0, y0 = res["core"]
        radius = 2.0 * res["ring_radius"]  # drawn outside the ring, so it hides nothing
        theta = np.linspace(-np.pi, np.pi, 181)
        # brightness against angle, from the averaged harmonics (normalised to 1 on average)
        relative = 1 + 2 * sum((c * np.exp(-1j * m * theta)).real for m, c in avg.items())
        outline = radius * (1 + self.RING_OUTLINE_GAIN * (relative - 1))
        ax.plot(
            x0 + radius * np.cos(theta), y0 + radius * np.sin(theta),
            color="cyan", lw=1.0, ls="--", clip_on=True,
        )
        ax.plot(
            x0 + outline * np.cos(theta), y0 + outline * np.sin(theta),
            color="cyan", lw=2.0, clip_on=True,
        )
        # an arrow pointing at the bright side, as long as the imbalance (x gain)
        tip = radius * self.RING_OUTLINE_GAIN * imbalance
        ax.annotate(
            "",
            xy=(x0 + tip * np.cos(np.radians(bright_deg)), y0 + tip * np.sin(np.radians(bright_deg))),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", color="cyan", lw=2),
            annotation_clip=True,
        )
        best = state["best"]
        settling = "" if state["n_frames"] >= self.RING_AVERAGE_FRAMES else "  (averaging...)"
        ax.text(
            0.02,
            0.02,
            f"ring imbalance {100 * imbalance:.1f} %"
            + (f"   best {100 * best:.1f} %" if best is not None else "")
            + f"{settling}\nbright side at {bright_deg:+.0f}\u00b0 (0\u00b0 = right, +90\u00b0 = down)"
            + f"\ntwo-fold (astigmatism) {100 * two_fold:.1f} %",
            transform=ax.transAxes,
            color="cyan",
            fontsize=11,
            weight="bold",
            va="bottom",
            ha="left",
        )
        self.display.obj.canvas.draw_idle()

    def get_and_display_beam_width(self, img_arr):
        """
        Fit a 2D Gaussian to the beam and draw its 1/e^2 ellipse; the crosshair follows it.

        The fit is done by fit_tools.locate_beam(), at a resolution matched to the beam.
        (It used to be done on the whole frame shrunk 10x by nearest-neighbour sampling:
        a beam ~25 px across - as on the far-field camera - was then only two samples
        wide, and the centre came out shifted by about 5 px up and to the left, because
        the shrinking samples the middle of each 10 px block while the result was mapped
        back as if it sampled its corner.)
        """

        gs_img_arr = self._as_grayscale_array(img_arr)
        try:
            beam = fit_tools.locate_beam(gs_img_arr)
        except FitError as exc:
            logging.debug(f"{self.log_ref}: Gaussian fit failed! [{exc}]")
            return
        x0, y0 = beam["x0"], beam["y0"]
        sigma_x, sigma_y, phi = beam["sigma_x"], beam["sigma_y"], beam["phi"]

        # reject an implausible fit instead of drawing it: a centre outside the frame or a
        # width comparable to the frame itself means the optimizer ran away, and drawing
        # that makes the ellipse (and the crosshair) jump about between frames
        n_rows, n_cols = gs_img_arr.shape
        if (
            not (0 <= x0 <= n_cols)
            or not (0 <= y0 <= n_rows)
            or max(sigma_x, sigma_y) > 3 * min(sigma_x, sigma_y)
            or sigma_x > n_cols / 3
            or sigma_y > n_rows / 3
        ):
            logging.debug(
                f"{self.log_ref}: Gaussian fit is irrational - not displayed "
                f"(x0={x0:.1f}, y0={y0:.1f}, sigma_x={sigma_x:.1f}, sigma_y={sigma_y:.1f}, "
                f"frame={n_cols}x{n_rows}). Centre the beam on the CCD and avoid saturation."
            )
            return

        # 1/e^2 diameter = 4 sigma
        px_mm = self.PIXEL_SIZE_UM * 1e-3
        diameter_mm = 2 * (sigma_x + sigma_y) * px_mm
        diameter_mm_err = 2 * abs(sigma_x - sigma_y) * px_mm

        logging.debug(
            f"{self.log_ref}: 1/e^2 width determined to be {diameter_mm:.3f} +/- "
            f"{diameter_mm_err:.3f} mm (fitted at {beam['factor']} px per sample)"
        )

        # plotting the 1/e^2 ellipse on top of the image. Ellipse wants degrees, and the
        # fit's phi turns the other way (checked: with -phi the drawn ellipse runs along
        # the 1/e^2 contour; with +phi a tilted beam got a mirrored ellipse)
        ellipse = Ellipse(
            xy=(x0, y0),
            width=4 * sigma_x,
            height=4 * sigma_y,
            angle=-np.degrees(phi),
        )
        ellipse.set_facecolor((0, 0, 0, 0))
        ellipse.set_edgecolor("red")

        self.display.obj.add_patch(
            ellipse,
            annotation=f"$1/e^2$: {diameter_mm:.3f}$\\pm${diameter_mm_err:.3f} mm\n$\\chi^2$={beam['chi_sq_norm']:.2f}",
        )

        # move crosshair to ellipse center (for beam co-alignment) - TESTESTEST
        self.display.obj.axes[0].cursor.move_to_pos(ellipse.get_center())


class ThorlabsCamera(BaseDevice, UC480, BaseCamera, metaclass=DeviceCheckerMetaClass):
    """Doc."""

    DEFAULT_PARAM_DICT = {"pixel_clock": 25, "framerate": 15.0, "exposure": 1.0}
    PIXEL_SIZE_UM = 3.6
    attrs: DeviceAttrs

    def __init__(self, app, cam_idx: int):

        self.attrs.param_widgets = QtWidgetCollection(
            led_widget=(f"ledCam{cam_idx}", "QIcon", "main", True),
            switch_widget=(f"videoSwitch{cam_idx}", "QIcon", "main", True),
            display=(f"ImgDisp{cam_idx}", None, "main", True),
            serial=(f"cam{cam_idx}Serial", "QLineEdit", "settings", False),
        )
        super().__init__(self.attrs, app)


class FlirCamera(BaseDevice, Spinnaker, BaseCamera, metaclass=DeviceCheckerMetaClass):
    """Doc."""

    # TODO: switch to Python 10 and then install pySpin
    # TODO: change the camera GUI such that the top and bottom camera displays
    # can show any of the connected cameras, to be chosen from a combobox.
    # Also, change the class names such that they describe the use of the camera (e.g. vortex cam, BFP cam, sample cam)
    # and get leave the index (1/2) to signify top (1) and bottom (2)

    DEFAULT_PARAM_DICT = {"pixel_clock": 25, "framerate": 15.0, "exposure": 1.0}
    PIXEL_SIZE_UM = 3.45

    attrs: DeviceAttrs

    def __init__(self, app, cam_idx: int):

        self.attrs.param_widgets = QtWidgetCollection(
            led_widget=(f"ledCam{cam_idx}", "QIcon", "main", True),
            switch_widget=(f"videoSwitch{cam_idx}", "QIcon", "main", True),
            display=(f"ImgDisp{cam_idx}", None, "main", True),
            serial=(f"cam{cam_idx}Serial", "QLineEdit", "settings", False),
        )
        super().__init__(self.attrs, app)


class Camera1(ThorlabsCamera):
    """Doc."""

    attrs = DeviceAttrs(
        log_ref="Camera 1",
    )

    def __init__(self, app):
        super().__init__(app, 1)


class Camera2(ThorlabsCamera):
    """Doc."""

    # camera 2 sits after the beam expander; with a 500 mm lens in front of it and the
    # camera at that lens's focal plane, its spot position reports beam angle, so one
    # pixel is 3.6 um * (180/63 mm) / 500 mm = 20.6 nm in the sample. Set to None if the
    # lens is not in place, in which case only pixels are reported.
    SAMPLE_NM_PER_PX = 20.6

    attrs = DeviceAttrs(
        log_ref="Camera 2",
    )

    def __init__(self, app):
        super().__init__(app, 2)
