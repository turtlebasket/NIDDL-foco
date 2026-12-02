"""NIDDL's out-of-process Vizi panel."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock, Thread

import cv2
import numpy as np
import tifffile
from vizi_plugin_sdk import command, panel_opened, serve

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "test_runs" / "run_hourglass_wres_l1_mp1_m2D_d1_1_0"
PANEL = "denoise"
MAX_LAYERS = 256


@dataclass
class Layer:
    name: str
    pixels: np.ndarray
    visible: bool
    low: float = field(init=False)
    high: float = field(init=False)

    def __post_init__(self):
        if self.pixels.ndim not in (2, 3):
            raise ValueError("Expected a 2D TIFF or a stack of Z slices.")
        self.low, self.high = float(np.nanmin(self.pixels)), float(np.nanmax(self.pixels))

    @property
    def slices(self):
        return self.pixels.shape[0] if self.pixels.ndim == 3 else 1

    def png(self, z):
        plane = self.pixels[z] if self.pixels.ndim == 3 else self.pixels
        if np.isfinite([self.low, self.high]).all() and self.high > self.low:
            display = np.nan_to_num((plane.astype(float) - self.low) / (self.high - self.low))
            display = np.rint(np.clip(display, 0, 1) * 255).astype(np.uint8)
        else:
            display = np.zeros(plane.shape, dtype=np.uint8)
        # Match the panel's image transport budget. TIFF predictions keep full precision.
        scale = min(1.0, 1024 / max(display.shape))
        if scale < 1:
            size = tuple(max(1, round(n * scale)) for n in display.shape[::-1])
            display = cv2.resize(display, size, interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".png", display)
        if not ok:
            raise OSError("Could not encode the image preview.")
        return encoded.tobytes()


@dataclass
class PanelState:
    paths: dict[str, str] = field(default_factory=lambda: dict(noisy="", reference="", model=""))
    layers: dict[str, Layer] = field(default_factory=dict)
    layer_number: int = 0
    z: int = 0
    busy: bool = False
    browsing: bool = False
    lock: RLock = field(default_factory=RLock)

    def add(self, name, pixels, *, visible=False):
        layer = Layer(name, pixels, visible)
        if len(self.layers) == MAX_LAYERS:
            del self.layers[next(iter(self.layers))]
        names = {entry.name for entry in self.layers.values()}
        suffix = 1
        while layer.name in names:
            layer.name = f"{name} [{suffix}]"
            suffix += 1
        self.layer_number += 1
        self.layers[str(self.layer_number)] = layer

    def show_layers(self, panel):
        panel.set_rows("layers", reversed(self.layers))
        panel.set_visible("layers", bool(self.layers))
        for key, layer in self.layers.items():
            panel.set_value("layer_name", layer.name, row=key)
            panel.set_value("layer_visible", layer.visible, row=key)
        self.show_slice(panel)

    def show_slice(self, panel):
        layer = next((entry for entry in reversed(self.layers.values()) if entry.visible), None)
        panel.set_visible("preview", layer is not None)
        stack = layer is not None and layer.slices > 1
        panel.set_visible("slices", stack)
        if layer is not None:
            z = max(0, min(self.z, layer.slices - 1))
            if stack:
                self.z = z
                panel.set_value("slice", str(z + 1))
                panel.set_value("slice_count", f"of {layer.slices}")
                panel.set_enabled("previous", z > 0)
                panel.set_enabled("next", z + 1 < layer.slices)
            panel.push_image("preview", layer.png(z))


state = PanelState()


def path_from_text(text):
    return Path(text).expanduser().absolute() if text and text != "." else None


def model_run(text):
    selected = path_from_text(text)
    if selected is not None and selected.is_dir():
        return selected, False
    return DEFAULT_RUN, True


@panel_opened(PANEL)
def show_panel(ctx):
    panel = ctx.panel(PANEL)
    with state.lock:
        for key, value in state.paths.items():
            panel.set_value(key, value)
        state.show_layers(panel)


def report(panel, message):
    panel.set_value("status", message)


def register_path_commands(key):
    @command(f"set-{key}")
    def set_path(ctx):
        with state.lock:
            state.paths[key] = str(ctx.args["value"])

    @command(f"browse-{key}")
    def browse_path(ctx):
        panel = ctx.panel(PANEL)
        with state.lock:
            if state.browsing:
                return
            state.browsing = True
            current = state.paths[key]

        def pick():
            try:
                selected = subprocess.run(
                    [sys.executable, __file__, "--pick", key, current],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.rstrip("\n")
                if selected:
                    with state.lock:
                        state.paths[key] = selected
                        panel.set_value(key, selected)
            except subprocess.CalledProcessError:
                report(panel, "The file chooser is unavailable. Enter the path in the panel.")
            finally:
                with state.lock:
                    state.browsing = False

        Thread(target=pick, daemon=True).start()


for field_name in ("noisy", "reference", "model"):
    register_path_commands(field_name)


@command("set-datatype")
def set_datatype(_ctx):
    # The selected model run determines the network for every data type.
    pass


@command("load-images")
def load_images(ctx):
    panel = ctx.panel(PANEL)
    with state.lock:
        noisy = path_from_text(state.paths["noisy"])
        reference = path_from_text(state.paths["reference"])
        try:
            if noisy is not None:
                state.add("noisy_img", tifffile.imread(noisy))
            if reference is not None and reference.is_file():
                state.add("gt_img", tifffile.imread(reference))
            report(panel, "Images loaded." if noisy is not None else "Please select noisy image")
        except (OSError, ValueError) as exc:
            report(panel, str(exc))
        state.show_layers(panel)


@command("layer-visibility")
def set_layer_visibility(ctx):
    with state.lock:
        layer = state.layers.get(ctx.args["row"])
        if layer is not None:
            layer.visible = bool(ctx.args["value"])
        state.show_slice(ctx.panel(PANEL))


@command("set-slice")
def set_slice(ctx):
    with state.lock:
        try:
            state.z = int(ctx.args["value"]) - 1
        except ValueError:
            pass
        state.show_slice(ctx.panel(PANEL))


def register_slice_step(direction, offset):
    @command(direction)
    def step(ctx):
        with state.lock:
            state.z += offset
            state.show_slice(ctx.panel(PANEL))


register_slice_step("previous-slice", -1)
register_slice_step("next-slice", 1)


@command("denoise-image")
def denoise(ctx):
    panel = ctx.panel(PANEL)
    with state.lock:
        noisy = path_from_text(state.paths["noisy"])
        if noisy is None:
            report(panel, "Please load images")
            return
        if not noisy.is_file():
            report(panel, f"Noisy image not found: {noisy}")
            return
        if state.busy:
            return
        run, default = model_run(state.paths["model"])
        if default and not all((run / name).is_file() for name in ("model_config.pickle", "model_weights.pt")):
            report(panel, "Default model unavailable. Select a trained model run folder.")
            return
        task = ctx.start_task("NIDDL Denoise", cancellable=False)
        state.busy = True
        report(panel, "Denoising with the default model…" if default else "Denoising…")

    def predict():
        try:
            import torch

            from inference import InfConfig, denoise_image, get_trained_model, get_trained_model_config

            config = InfConfig({"run": run})
            model_config = get_trained_model_config(config)
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            model = get_trained_model(config, model_config).to(device)
            result = denoise_image(noisy, model_config, model, device)
            with state.lock:
                state.z = 0
                state.add("denoised_img", result, visible=True)
                state.show_layers(panel)
                report(panel, f"Denoised {noisy.name}" + (" with the default model." if default else "."))
        except Exception as exc:
            report(panel, f"Denoising failed: {exc}")
            task.done(str(exc))
        else:
            task.done()
        finally:
            with state.lock:
                state.busy = False

    Thread(target=predict, daemon=True).start()


def pick_path(key, current):
    import tkinter as tk
    from tkinter import filedialog

    # A uv-managed interpreter keeps Tcl/Tk scripts outside the plugin venv.
    library = Path(sys.base_prefix) / "lib"
    for name, version, init in (
        ("TCL", tk.TclVersion, "init.tcl"),
        ("TK", tk.TkVersion, "tk.tcl"),
    ):
        bundle = library / f"{name.lower()}{version}"
        if (bundle / init).is_file():
            os.environ.setdefault(f"{name}_LIBRARY", str(bundle))

    initial = path_from_text(current)
    parent = initial if initial is not None and initial.is_dir() else (
        initial.parent if initial is not None else Path.home()
    )
    dialog = tk.Tk()
    dialog.withdraw()
    try:
        if key == "model":
            selected = filedialog.askdirectory(
                parent=dialog, title="Select trained model run", initialdir=parent
            )
        else:
            title = "Select noisy image" if key == "noisy" else "Select reference image"
            selected = filedialog.askopenfilename(
                parent=dialog, title=title, initialdir=parent,
                filetypes=[("TIFF images", ("*.tif", "*.tiff")), ("All files", "*")],
            )
        if selected:
            print(selected)
    finally:
        dialog.destroy()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--pick"]:
        pick_path(*sys.argv[2:])
    else:
        serve(plugin_id="org.focolab.niddl")
