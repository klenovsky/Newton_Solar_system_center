#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit web application: Solar-System reference-frame playground.

Left panel:
    Newtonian N-body solution in barycentric/inertial-like coordinates.

Right panel:
    The same Newtonian solution transformed into a body-fixed translated
    coordinate frame where a selected body (Sun or any planet) is kept at the
    origin at every time.

This is an educational visualization of reference frames. It does not claim
that the chosen central body is dynamically privileged; it shows that positions
can be described relative to any chosen origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import math
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy.integrate import solve_ivp


# =============================================================================
# Physical constants and Solar-System data
# =============================================================================

G_MODEL = 4.0 * math.pi * math.pi       # AU^3 / (M_sun yr^2)
DAYS_PER_YEAR = 365.25
SUN_RADIUS_KM = 696_340.0
MSUN_KG = 1.98847e30
SOFTENING_AU_DEFAULT = 1.0e-6
PLOT_UIREVISION = "solar-reference-frame-user-view"


@dataclass(frozen=True)
class BodyData:
    name: str
    mass_msun: float
    radius_km: float
    semi_major_au: float
    inclination_deg: float
    phase_deg: float
    color: str


# Rounded public NASA/JPL-style physical parameters and simple approximate
# orbital elements. The elements are used only to build didactic initial
# conditions, not a date-specific ephemeris.
BODIES: tuple[BodyData, ...] = (
    BodyData("Sun", 1.0, SUN_RADIUS_KM, 0.0, 0.0, 0.0, "gold"),
    BodyData("Mercury", 0.330103e24 / MSUN_KG, 2439.4, 0.38709927, 7.00497902, 252.25032350, "dimgray"),
    BodyData("Venus", 4.86731e24 / MSUN_KG, 6051.8, 0.72333566, 3.39467605, 181.97909950, "orange"),
    BodyData("Earth", 5.97217e24 / MSUN_KG, 6371.0084, 1.00000261, -0.00001531, 100.46457166, "royalblue"),
    BodyData("Mars", 0.641691e24 / MSUN_KG, 3389.50, 1.52371034, 1.84969142, -4.55343205, "red"),
    BodyData("Jupiter", 1898.125e24 / MSUN_KG, 69911.0, 5.20288700, 1.30439695, 34.39644051, "sienna"),
    BodyData("Saturn", 568.317e24 / MSUN_KG, 58232.0, 9.53667594, 2.48599187, 49.95424423, "peru"),
    BodyData("Uranus", 86.8099e24 / MSUN_KG, 25362.0, 19.18916464, 0.77263783, 313.23810451, "cyan"),
    BodyData("Neptune", 102.4092e24 / MSUN_KG, 24622.0, 30.06992276, 1.77004347, -55.12002969, "purple"),
)

BODY_NAMES = tuple(body.name for body in BODIES)
PLANET_NAMES = tuple(body.name for body in BODIES[1:])
PLANET_MAX_RADIUS_KM = max(body.radius_km for body in BODIES[1:])


# =============================================================================
# Language / UI text
# =============================================================================

LANGUAGE_OPTIONS = ("English", "Čeština")

BODY_NAME_CS = {
    "Sun": "Slunce",
    "Mercury": "Merkur",
    "Venus": "Venuše",
    "Earth": "Země",
    "Mars": "Mars",
    "Jupiter": "Jupiter",
    "Saturn": "Saturn",
    "Uranus": "Uran",
    "Neptune": "Neptun",
}

VIEW_OPTIONS = ("Inner planets", "To Jupiter", "All planets")
VIEW_LABELS = {
    "en": {"Inner planets": "Inner planets", "To Jupiter": "To Jupiter", "All planets": "All planets"},
    "cs": {"Inner planets": "Vnitřní planety", "To Jupiter": "Po Jupiter", "All planets": "Všechny planety"},
}

AXIS_MODES = ("Fixed by selected region", "Fit full computed trajectory")

UI_TEXT = {
    "en": {
        "title": "Solar-System reference frames: barycentric Newton solution vs. body-fixed view",
        "build": "Build: reference-frame Solar System v2 (on-the-fly recompute + GIF export)",
        "presets": "Presets",
        "reset": "Reset to initial values",
        "what": "What this app computes",
        "reference_body": "Body fixed in the right panel",
        "reference_help": "The right panel uses the same Newtonian solution, but subtracts this body's position at every time.",
        "global": "Physical and numerical controls",
        "displayed_region": "Displayed region",
        "axis_mode": "View-box scaling mode",
        "axis_fixed": "Fixed by selected region",
        "axis_fit": "Fit full computed trajectory",
        "view_half_width": "Fixed view-box half-width [AU]",
        "sim_time": "Simulated time [yr]",
        "frames": "Stored/displayed frames",
        "max_step_days": "Maximum solver step [days]",
        "rtol": "log10(relative solver tolerance)",
        "atol": "log10(absolute solver tolerance)",
        "softening": "log10(softening ε [AU])",
        "mass_scaling": "Individual mass scaling",
        "distance_scaling": "Individual distance scaling",
        "apply": "Apply and recompute",
        "apply_help": "Changes to physical sliders now recompute the trajectories automatically on the next Streamlit rerun. No Apply button is required.",
        "auto_recompute_note": "Auto recompute is enabled: changing a physical slider immediately triggers a new cached numerical solution.",
        "visual": "Visual controls",
        "trail": "Trail length [frames]",
        "progressive": "Progressive trails",
        "gamma": "Planet size compression gamma",
        "sun_marker": "Sun marker diameter [px]",
        "planet_min": "Minimum planet diameter [px]",
        "planet_max": "Largest planet diameter [px]",
        "max_anim": "Max Plotly animation frames",
        "frame_duration": "Animation frame duration [ms]",
        "spinner": "Solving Newtonian equations with SciPy...",
        "left_title": "Newton gravity: barycentric coordinates",
        "right_title": "Same Newton solution: {body}-fixed coordinates",
        "fig_title": "Solar-System Newtonian solution and translated reference frame",
        "play": "Play",
        "pause": "Pause",
        "reset_anim": "Reset",
        "current_time": "Displayed time",
        "energy_drift": "Relative energy drift",
        "momentum_cm": "CM drift",
        "steps": "Solver evaluations",
        "status_success": "Solver status",
        "warning_solver": "The ODE solver did not finish successfully. Try looser tolerances, a shorter time, or a larger maximum step.",
        "caption": "The right panel is not a second integration. It is the same trajectory after the translation r'ᵢ(t)=rᵢ(t)-r_ref(t). Manual zoom/rotation works in both panels.",
        "params": "Current body parameters",
        "body": "body",
        "mass_scale": "mass scale",
        "distance_scale": "distance scale",
        "model_mass": "model mass [M_sun]",
        "source_note": "The simplified planet data and initial circular orbits are intended for education, not precision ephemerides.",
        "axis_caption": "In fixed mode, the box is set by the selected region or the fixed half-width. In fit mode, it encloses the computed trajectories in both panels.",
        "download": "Download protocol TXT",
        "export": "Export",
        "gif_frames": "Animated GIF frames",
        "gif_fps": "GIF frame rate [fps]",
        "generate_gif": "Generate downloadable GIF video",
        "download_gif": "Download GIF video",
        "gif_help": "GIF rendering is done on the server with Matplotlib/Pillow. It may take some time on Streamlit Cloud; start with 60--80 frames.",
    },
    "cs": {
        "title": "Vztažné soustavy ve Sluneční soustavě: barycentrické Newtonovo řešení vs. pohled z vybraného tělesa",
        "build": "Build: reference-frame Solar System v2 (on-the-fly recompute + GIF export)",
        "presets": "Přednastavení",
        "reset": "Obnovit výchozí hodnoty",
        "what": "Co tato aplikace počítá",
        "reference_body": "Těleso zafixované v pravém panelu",
        "reference_help": "Pravý panel používá stejné Newtonovo řešení, ale v každém čase odečte polohu tohoto tělesa.",
        "global": "Fyzikální a numerické ovládání",
        "displayed_region": "Zobrazená oblast",
        "axis_mode": "Režim škálování boxu",
        "axis_fixed": "Pevně podle vybrané oblasti",
        "axis_fit": "Přizpůsobit celé spočtené trajektorii",
        "view_half_width": "Pevná polovina šířky boxu [AU]",
        "sim_time": "Simulovaný čas [rok]",
        "frames": "Uložené/zobrazené snímky",
        "max_step_days": "Maximální krok řešiče [dny]",
        "rtol": "log10(relativní tolerance řešiče)",
        "atol": "log10(absolutní tolerance řešiče)",
        "softening": "log10(softening ε [AU])",
        "mass_scaling": "Škálování hmotností",
        "distance_scaling": "Škálování vzdáleností",
        "apply": "Použít a přepočítat",
        "apply_help": "Změny fyzikálních sliderů nyní automaticky spustí nový cachovaný numerický výpočet při dalším rerunu Streamlitu. Tlačítko Použít není potřeba.",
        "auto_recompute_note": "Automatický přepočet je zapnutý: změna fyzikálního slideru ihned vyvolá nové cachované numerické řešení.",
        "visual": "Vizuální ovládání",
        "trail": "Délka stopy [snímky]",
        "progressive": "Progresivní stopy",
        "gamma": "Komprese velikosti planet gamma",
        "sun_marker": "Průměr značky Slunce [px]",
        "planet_min": "Minimální průměr planety [px]",
        "planet_max": "Průměr největší planety [px]",
        "max_anim": "Maximální počet snímků animace Plotly",
        "frame_duration": "Doba snímku animace [ms]",
        "spinner": "Řeším Newtonovy rovnice pomocí SciPy...",
        "left_title": "Newtonova gravitace: barycentrické souřadnice",
        "right_title": "Stejné Newtonovo řešení: souřadnice fixované na {body}",
        "fig_title": "Newtonovské řešení Sluneční soustavy a posunutá vztažná soustava",
        "play": "Spustit",
        "pause": "Pozastavit",
        "reset_anim": "Reset",
        "current_time": "Zobrazený čas",
        "energy_drift": "Relativní drift energie",
        "momentum_cm": "Drift těžiště",
        "steps": "Vyhodnocení řešiče",
        "status_success": "Stav řešiče",
        "warning_solver": "ODE řešič neskončil úspěšně. Zkuste volnější tolerance, kratší čas nebo větší maximální krok.",
        "caption": "Pravý panel není druhá integrace. Je to stejná trajektorie po translaci r'ᵢ(t)=rᵢ(t)-r_ref(t). Ruční zoom/rotace fungují v obou panelech.",
        "params": "Aktuální parametry těles",
        "body": "těleso",
        "mass_scale": "škálování hmotnosti",
        "distance_scale": "škálování vzdálenosti",
        "model_mass": "modelová hmotnost [M_sun]",
        "source_note": "Zjednodušená data planet a počáteční kruhové dráhy slouží k výuce, ne jako přesné efemeridy.",
        "axis_caption": "V pevném režimu je box určen vybranou oblastí nebo pevnou polovinou šířky. V režimu fit zahrne spočtené trajektorie v obou panelech.",
        "download": "Stáhnout protokol TXT",
        "export": "Export",
        "gif_frames": "Počet snímků animovaného GIFu",
        "gif_fps": "Snímková frekvence GIFu [fps]",
        "generate_gif": "Vygenerovat stažitelný GIF",
        "download_gif": "Stáhnout GIF video",
        "gif_help": "GIF se renderuje na serveru pomocí Matplotlib/Pillow. Na Streamlit Cloud to může chvíli trvat; začněte např. s 60--80 snímky.",
    },
}


def lang_code() -> str:
    return "cs" if st.session_state.get("language") == "Čeština" else "en"


def tr(lang: str, key: str, **kwargs: object) -> str:
    text = UI_TEXT[lang][key]
    return text.format(**kwargs) if kwargs else text


def body_display_name(name_or_body: str | BodyData, lang: str) -> str:
    name = name_or_body.name if isinstance(name_or_body, BodyData) else str(name_or_body)
    return BODY_NAME_CS.get(name, name) if lang == "cs" else name


def view_label(view: str, lang: str) -> str:
    return VIEW_LABELS[lang].get(view, view)


def axis_mode_label(mode: str, lang: str) -> str:
    if mode == "Fixed by selected region":
        return tr(lang, "axis_fixed")
    if mode == "Fit full computed trajectory":
        return tr(lang, "axis_fit")
    return mode


# =============================================================================
# Mechanics and numerical integration
# =============================================================================


def rotation_x(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=float)


def barycentric_transform(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total_mass = float(np.sum(masses))
    r_cm = np.sum(pos * masses[:, None], axis=0) / total_mass
    v_cm = np.sum(vel * masses[:, None], axis=0) / total_mass
    return pos - r_cm[None, :], vel - v_cm[None, :]


def build_initial_conditions(
    sun_mass_log10: float,
    planet_mass_log10: Sequence[float],
    planet_distance_scale: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(BODIES)
    masses = np.zeros(n, dtype=float)
    pos = np.zeros((n, 3), dtype=float)
    vel = np.zeros((n, 3), dtype=float)

    masses[0] = max(10.0 ** float(sun_mass_log10), 1.0e-15) * BODIES[0].mass_msun

    for i, body in enumerate(BODIES[1:], start=1):
        m_factor = 10.0 ** float(planet_mass_log10[i - 1])
        d_factor = max(float(planet_distance_scale[i - 1]), 1.0e-4)
        masses[i] = max(m_factor, 0.0) * body.mass_msun

        r = max(body.semi_major_au * d_factor, 1.0e-8)
        phase = math.radians(body.phase_deg)
        inc = math.radians(body.inclination_deg)
        local_pos = np.array((r * math.cos(phase), r * math.sin(phase), 0.0), dtype=float)
        speed = math.sqrt(G_MODEL * (masses[0] + masses[i]) / r)
        local_vel = np.array((-speed * math.sin(phase), speed * math.cos(phase), 0.0), dtype=float)
        rot = rotation_x(inc)
        pos[i] = rot @ local_pos
        vel[i] = rot @ local_vel

    return barycentric_transform(pos, vel, masses) + (masses,)


def acceleration_newton_vectorized(pos: np.ndarray, masses: np.ndarray, G: float, eps: float) -> np.ndarray:
    """Vectorized Newtonian N-body acceleration with Plummer-like softening."""
    dr = pos[:, None, :] - pos[None, :, :]              # r_i - r_j
    r2 = np.einsum("ijk,ijk->ij", dr, dr) + eps * eps
    np.fill_diagonal(r2, np.inf)
    inv_r3 = 1.0 / (r2 * np.sqrt(r2))
    return -G * np.sum(dr * inv_r3[:, :, None] * masses[None, :, None], axis=1)


def rhs_flat(t: float, state: np.ndarray, masses: np.ndarray, G: float, eps: float) -> np.ndarray:
    n = len(masses)
    pos = state[: 3 * n].reshape((n, 3))
    vel = state[3 * n :].reshape((n, 3))
    acc = acceleration_newton_vectorized(pos, masses, G, eps)
    return np.concatenate((vel.reshape(-1), acc.reshape(-1)))


def newtonian_energy(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray, G: float, eps: float) -> float:
    kinetic = 0.5 * float(np.sum(masses * np.sum(vel * vel, axis=1)))
    potential = 0.0
    n = len(masses)
    for i in range(n):
        for j in range(i + 1, n):
            r = math.sqrt(float(np.dot(pos[i] - pos[j], pos[i] - pos[j])) + eps * eps)
            potential += -G * masses[i] * masses[j] / r
    return kinetic + potential


@st.cache_data(show_spinner=False)
def simulate_cached(
    total_years: float,
    n_frames: int,
    max_step_days: float,
    log10_rtol: float,
    log10_atol: float,
    log10_softening: float,
    sun_mass_log10: float,
    planet_mass_log10: tuple[float, ...],
    planet_distance_scale: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Integrate Newtonian N-body equations with SciPy DOP853."""
    pos0, vel0, masses = build_initial_conditions(sun_mass_log10, planet_mass_log10, planet_distance_scale)
    n = len(masses)
    y0 = np.concatenate((pos0.reshape(-1), vel0.reshape(-1)))
    times = np.linspace(0.0, float(total_years), int(max(n_frames, 2)))
    max_step = max(float(max_step_days), 0.01) / DAYS_PER_YEAR
    eps = 10.0 ** float(log10_softening)
    rtol = 10.0 ** float(log10_rtol)
    atol = 10.0 ** float(log10_atol)

    sol = solve_ivp(
        rhs_flat,
        (0.0, float(total_years)),
        y0,
        args=(masses, G_MODEL, eps),
        method="DOP853",
        t_eval=times,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )

    if sol.y.shape[1] != len(times):
        # In a rare failure case, return whatever the solver produced on its own
        # grid so the app can still display diagnostics.
        times = np.asarray(sol.t, dtype=float)

    y = sol.y.T
    frames_pos = y[:, : 3 * n].reshape((len(times), n, 3))
    frames_vel = y[:, 3 * n :].reshape((len(times), n, 3))

    e0 = newtonian_energy(frames_pos[0], frames_vel[0], masses, G_MODEL, eps)
    e1 = newtonian_energy(frames_pos[-1], frames_vel[-1], masses, G_MODEL, eps)
    energy_drift = abs((e1 - e0) / e0) if e0 != 0.0 else 0.0
    cm0 = np.sum(frames_pos[0] * masses[None, :, None], axis=1)[0] / np.sum(masses)
    cm1 = np.sum(frames_pos[-1] * masses[None, :, None], axis=1)[0] / np.sum(masses)
    cm_drift = float(np.linalg.norm(cm1 - cm0))
    diag = {
        "energy_drift": float(energy_drift),
        "cm_drift": cm_drift,
        "nfev": int(sol.nfev),
        "success": bool(sol.success),
    }
    return times, frames_pos, frames_vel, masses, diag


# =============================================================================
# Plotting helpers
# =============================================================================


def visible_indices_for_view(view: str) -> list[int]:
    if view == "Inner planets":
        return list(range(0, 5))
    if view == "To Jupiter":
        return list(range(0, 6))
    return list(range(0, len(BODIES)))


def fixed_half_range_for_view(view: str, planet_distance_scale: Sequence[float], user_half_width: float) -> float:
    indices = visible_indices_for_view(view)
    max_r = max(float(user_half_width), 0.1)
    for idx in indices:
        if idx == 0:
            continue
        scale = float(planet_distance_scale[idx - 1])
        max_r = max(max_r, 1.25 * BODIES[idx].semi_major_au * max(scale, 1.0e-4))
    return max_r


def shifted_to_reference(frames: np.ndarray, ref_idx: int) -> np.ndarray:
    return frames - frames[:, ref_idx : ref_idx + 1, :]


def marker_sizes(indices: Sequence[int], gamma: float, sun_size: float, planet_min: float, planet_max: float) -> list[float]:
    sizes = []
    for idx in indices:
        body = BODIES[idx]
        if idx == 0:
            sizes.append(float(sun_size))
        else:
            normalized = max(body.radius_km / PLANET_MAX_RADIUS_KM, 1.0e-12)
            sizes.append(float(planet_min + (planet_max - planet_min) * normalized ** gamma))
    return sizes


def downsample_indices(n: int, max_count: int) -> list[int]:
    if n <= max_count:
        return list(range(n))
    return sorted(set(np.linspace(0, n - 1, int(max_count)).astype(int).tolist()))


def trail_indices(frame_index: int, trail_frames: int, progressive: bool) -> slice:
    fidx = max(int(frame_index), 0)
    if progressive:
        start = max(0, fidx - max(int(trail_frames), 1) + 1)
        return slice(start, fidx + 1)
    return slice(0, fidx + 1)


def axis_range(
    mode: str,
    view: str,
    user_half_width: float,
    planet_distance_scale: Sequence[float],
    frames_left: np.ndarray,
    frames_right: np.ndarray,
    indices: Sequence[int],
) -> tuple[float, float]:
    if mode == "Fit full computed trajectory":
        pts = np.concatenate((frames_left[:, indices, :].reshape((-1, 3)), frames_right[:, indices, :].reshape((-1, 3))), axis=0)
        half = float(np.nanmax(np.abs(pts))) if pts.size else 1.0
        if not np.isfinite(half):
            half = 1.0
        half = max(1.15 * half, 0.1)
    else:
        half = fixed_half_range_for_view(view, planet_distance_scale, user_half_width)
    return -half, half


def make_reference_frame_figure(
    times: np.ndarray,
    frames_left: np.ndarray,
    frames_right: np.ndarray,
    frame_index: int,
    visible_indices: Sequence[int],
    reference_body: str,
    trail_frames: int,
    progressive_trails: bool,
    sizes: Sequence[float],
    axis_limits: tuple[float, float],
    max_animation_frames: int,
    frame_duration_ms: int,
    lang: str,
) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(tr(lang, "left_title"), tr(lang, "right_title", body=body_display_name(reference_body, lang))),
        horizontal_spacing=0.02,
    )

    body_labels = [body_display_name(BODIES[i], lang) for i in visible_indices]
    colors = [BODIES[i].color for i in visible_indices]
    frame_index = int(np.clip(frame_index, 0, len(times) - 1))

    def add_panel(frames: np.ndarray, col: int, prefix: str) -> None:
        sl = trail_indices(frame_index, trail_frames, progressive_trails)
        for idx in visible_indices:
            body = BODIES[idx]
            xyz = frames[sl, idx, :]
            fig.add_trace(
                go.Scatter3d(
                    x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                    mode="lines",
                    line=dict(width=2, color=body.color),
                    name=f"{prefix} {body_display_name(body, lang)} trail",
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1, col=col,
            )
        pts = frames[frame_index, visible_indices, :]
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="markers+text",
                marker=dict(size=list(sizes), color=colors, opacity=0.98, sizemode="diameter"),
                text=body_labels,
                textposition="top center",
                showlegend=False,
                name=f"{prefix} bodies",
                hovertemplate="%{text}<br>x=%{x:.3f} AU<br>y=%{y:.3f} AU<br>z=%{z:.3f} AU<extra></extra>",
            ),
            row=1, col=col,
        )

    add_panel(frames_left, 1, "Barycentric")
    add_panel(frames_right, 2, "Body-fixed")

    axis_min, axis_max = axis_limits
    axis_common = dict(autorange=False, range=[axis_min, axis_max], showspikes=False)
    scene_template = dict(
        xaxis=dict(title="x [AU]", **axis_common),
        yaxis=dict(title="y [AU]", **axis_common),
        zaxis=dict(title="z [AU]", **axis_common),
        aspectmode="cube",
        uirevision=PLOT_UIREVISION,
    )
    fig.update_layout(
        scene=scene_template,
        scene2=scene_template,
        height=760,
        margin=dict(l=5, r=5, t=75, b=5),
        title=f"{tr(lang, 'fig_title')}: t = {times[frame_index]:.2f} yr",
        uirevision=PLOT_UIREVISION,
        transition=dict(duration=0),
    )

    selected_frames = downsample_indices(len(times), max_animation_frames)
    trace_count_per_panel = len(visible_indices) + 1
    total_traces = 2 * trace_count_per_panel
    animation_frames = []
    for fidx in selected_frames:
        frame_data = []
        for frames in (frames_left, frames_right):
            sl = trail_indices(fidx, trail_frames, progressive_trails)
            for idx in visible_indices:
                xyz = frames[sl, idx, :]
                frame_data.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2]))
            pts = frames[fidx, visible_indices, :]
            frame_data.append(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], text=body_labels))
        animation_frames.append(go.Frame(data=frame_data, traces=list(range(total_traces)), name=str(fidx)))

    fig.frames = animation_frames
    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.02,
                y=1.08,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(label=tr(lang, "play"), method="animate", args=[None, {"frame": {"duration": int(frame_duration_ms), "redraw": True}, "transition": {"duration": 0}, "fromcurrent": True}]),
                    dict(label=tr(lang, "pause"), method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]),
                    dict(label=tr(lang, "reset_anim"), method="animate", args=[[str(selected_frames[0])], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.1,
                y=0.01,
                len=0.8,
                steps=[
                    dict(
                        method="animate",
                        label=f"{times[fidx]:.1f}",
                        args=[[str(fidx)], {"frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}, "mode": "immediate"}],
                    )
                    for fidx in selected_frames
                ],
            )
        ],
    )
    return fig


# =============================================================================
# Defaults, reset and protocol
# =============================================================================

DEFAULT_UI: dict[str, object] = {
    "language": "English",
    "view": "To Jupiter",
    "reference_body": "Earth",
    "axis_mode": "Fixed by selected region",
    "view_half_width": 6.5,
    "total_years": 12.0,
    "n_frames": 360,
    "max_step_days": 3.0,
    "log10_rtol": -8.0,
    "log10_atol": -11.0,
    "log10_softening": -6.0,
    "sun_mass_log10": 0.0,
    "trail_frames": 240,
    "progressive_trails": True,
    "size_gamma": 0.25,
    "sun_marker": 7.0,
    "planet_min": 7.0,
    "planet_max": 13.0,
    "max_animation_frames": 180,
    "frame_duration_ms": 45,
    "gif_frame_count": 80,
    "gif_fps": 12,
}

for pname in PLANET_NAMES:
    DEFAULT_UI[f"mass_{pname}"] = 0.0
    DEFAULT_UI[f"dist_{pname}"] = 1.0


def ensure_state() -> None:
    for k, v in DEFAULT_UI.items():
        st.session_state.setdefault(k, v)


def reset_values_keep_language() -> None:
    current_language = st.session_state.get("language", DEFAULT_UI["language"])
    for k, v in DEFAULT_UI.items():
        if k == "language":
            continue
        st.session_state[k] = v
    st.session_state["language"] = current_language
    st.session_state.pop("_needs_rerun_after_reset", None)


def request_reset() -> None:
    st.session_state["_reset_requested"] = True


def apply_reset_if_needed() -> None:
    if st.session_state.pop("_reset_requested", False):
        reset_values_keep_language()


def generate_protocol(
    lang: str,
    times: np.ndarray,
    frames_left: np.ndarray,
    frames_right: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    reference_body: str,
    diag: dict[str, float],
    mass_scales: Sequence[float],
    distance_scales: Sequence[float],
) -> str:
    lines = []
    lines.append("Solar-System reference-frame simulation protocol")
    lines.append("=================================================")
    lines.append(f"Final time: {times[-1]:.9g} yr")
    lines.append(f"Reference body fixed in right panel: {reference_body}")
    lines.append(f"Relative energy drift: {diag['energy_drift']:.6e}")
    lines.append(f"Center-of-mass drift: {diag['cm_drift']:.6e} AU")
    lines.append(f"Solver evaluations: {diag['nfev']}")
    lines.append(f"Solver success: {diag['success']}")
    lines.append("")
    lines.append("Initial barycentric state")
    lines.append("-------------------------")
    for i, body in enumerate(BODIES):
        r = frames_left[0, i]
        v = velocities[0, i]
        lines.append(f"{body.name}: mass={masses[i]:.16e} M_sun, r=({r[0]:.16e}, {r[1]:.16e}, {r[2]:.16e}) AU, v=({v[0]:.16e}, {v[1]:.16e}, {v[2]:.16e}) AU/yr")
    lines.append("")
    lines.append("Final barycentric positions")
    lines.append("---------------------------")
    for i, body in enumerate(BODIES):
        r = frames_left[-1, i]
        lines.append(f"{body.name}: r=({r[0]:.16e}, {r[1]:.16e}, {r[2]:.16e}) AU")
    lines.append("")
    lines.append("Final body-fixed positions")
    lines.append("--------------------------")
    for i, body in enumerate(BODIES):
        r = frames_right[-1, i]
        lines.append(f"{body.name}: r'=({r[0]:.16e}, {r[1]:.16e}, {r[2]:.16e}) AU")
    return "\n".join(lines) + "\n"



def render_reference_frame_gif(
    times: np.ndarray,
    frames_left: np.ndarray,
    frames_right: np.ndarray,
    visible_indices: Sequence[int],
    reference_body: str,
    trail_frames: int,
    progressive_trails: bool,
    sizes: Sequence[float],
    axis_limits: tuple[float, float],
    gif_frame_count: int,
    gif_fps: int,
    lang: str,
) -> bytes:
    """Render the current reference-frame simulation as a downloadable GIF.

    The interactive Plotly chart is excellent for browser-side exploration, but
    Streamlit cannot directly record that view as a file.  This helper therefore
    renders a lightweight two-panel Matplotlib animation on demand and encodes it
    with Pillow.  It uses the already-computed Newtonian trajectory; no new ODE
    integration is performed for the GIF.
    """
    if len(times) < 2:
        raise ValueError("At least two frames are required for GIF export.")

    gif_frame_count = int(max(2, min(gif_frame_count, len(times))))
    gif_fps = int(max(1, gif_fps))
    selected = np.linspace(0, len(times) - 1, gif_frame_count).astype(int)
    selected = np.unique(selected)

    title_left = tr(lang, "left_title")
    title_right = tr(lang, "right_title", body=body_display_name(reference_body, lang))
    main_title = tr(lang, "fig_title")
    labels = [body_display_name(BODIES[i], lang) for i in visible_indices]

    axis_min, axis_max = axis_limits
    fig = plt.figure(figsize=(12.6, 6.2), dpi=110)
    ax_l = fig.add_subplot(1, 2, 1, projection="3d")
    ax_r = fig.add_subplot(1, 2, 2, projection="3d")
    axes = (ax_l, ax_r)
    for ax, title in zip(axes, (title_left, title_right)):
        ax.set_title(title)
        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.set_zlim(axis_min, axis_max)
        ax.set_xlabel("x [AU]")
        ax.set_ylabel("y [AU]")
        ax.set_zlabel("z [AU]")
        ax.view_init(elev=22.0, azim=45.0)
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass

    line_sets: list[list[object]] = []
    marker_sets: list[list[object]] = []
    label_sets: list[list[object]] = []
    for ax in axes:
        model_lines = []
        model_markers = []
        model_labels = []
        for idx, label, marker_size in zip(visible_indices, labels, sizes):
            color = BODIES[idx].color
            (line,) = ax.plot([], [], [], color=color, linewidth=1.25, alpha=0.85)
            (marker,) = ax.plot([], [], [], marker="o", linestyle="None", color=color, markersize=max(2.0, 0.85 * float(marker_size)))
            text = ax.text(0.0, 0.0, 0.0, label, fontsize=7, color="black", ha="left", va="bottom")
            model_lines.append(line)
            model_markers.append(marker)
            model_labels.append(text)
        line_sets.append(model_lines)
        marker_sets.append(model_markers)
        label_sets.append(model_labels)

    time_text = fig.text(0.5, 0.965, "", ha="center", va="top", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    def update(k: int):
        fidx = int(selected[k])
        sl = trail_indices(fidx, trail_frames, progressive_trails)
        for model_index, frames in enumerate((frames_left, frames_right)):
            for local_i, idx in enumerate(visible_indices):
                xyz = frames[sl, idx, :]
                line_sets[model_index][local_i].set_data_3d(xyz[:, 0], xyz[:, 1], xyz[:, 2])
                p = frames[fidx, idx, :]
                marker_sets[model_index][local_i].set_data_3d([p[0]], [p[1]], [p[2]])
                label = label_sets[model_index][local_i]
                offset = 0.012 * max(abs(axis_min), abs(axis_max), 1.0)
                label.set_position((p[0] + offset, p[1] + offset))
                label.set_3d_properties(p[2] + offset, zdir="z")
        time_text.set_text(f"{main_title}: t = {times[fidx]:.2f} yr")
        artists = []
        for group in line_sets + marker_sets + label_sets:
            artists.extend(group)
        return artists + [time_text]

    anim = FuncAnimation(fig, update, frames=len(selected), interval=1000.0 / gif_fps, blit=False)
    with tempfile.NamedTemporaryFile(suffix=".gif", delete=True) as tmp:
        anim.save(tmp.name, writer=PillowWriter(fps=gif_fps))
        tmp.seek(0)
        data = tmp.read()
    plt.close(fig)
    return data


# =============================================================================
# Model description
# =============================================================================


def render_description(lang: str) -> None:
    if lang == "cs":
        st.markdown(
            """
Tato aplikace ukazuje stejný Newtonovský pohyb Sluneční soustavy ve dvou různých souřadnicových soustavách.
Levý panel je barycentrický pohled, tedy souřadnice s těžištěm soustavy přibližně v klidu. Pravý panel není nové fyzikální řešení, ale přesná translace téhož řešení do soustavy, ve které je vybrané těleso stále v počátku.

To demonstruje jednoduchou, ale důležitou myšlenku: **volba středu souřadnic není fyzikální tvrzení**. Lze tedy například vykreslit Sluneční soustavu tak, že Země je v počátku. Tím se ale neříká, že Země je dynamicky výsadní nebo že by šlo o inerciální soustavu. Zemsky fixovaná soustava je obecně zrychlená/neinerciální a pohyb ostatních těles v ní vypadá složitěji.

### Rovnice pohybu
Aplikace řeší Newtonovy rovnice pro bodové hmotnosti
            """
        )
        st.latex(r"\dot{\mathbf r}_i=\mathbf v_i")
        st.latex(r"\dot{\mathbf v}_i=-\sum_{j\ne i}Gm_j\frac{\mathbf r_i-\mathbf r_j}{\left(|\mathbf r_i-\mathbf r_j|^2+\epsilon^2\right)^{3/2}}")
        st.markdown(
            """
V kódu se akcelerace počítají vektorově pomocí NumPy broadcastingu, tedy bez explicitní dvojité Python smyčky přes dvojice těles. Integrace probíhá pomocí `scipy.integrate.solve_ivp` s metodou DOP853. Použité jednotky jsou AU, juliánský rok a hmotnost Slunce, takže
            """
        )
        st.latex(r"G=4\pi^2\;{\rm AU^3}\,{\rm M_\odot^{-1}}\,{\rm yr^{-2}}")
        st.markdown(
            """
Malý softening `ε` pouze potlačuje numerické singularity při extrémně blízkém průletu; není to fyzikální velikost planety.

### Transformace souřadnic
Je-li jako fixované těleso zvoleno těleso `k`, pravý panel kreslí relativní souřadnice
            """
        )
        st.latex(r"\mathbf r'_i(t)=\mathbf r_i(t)-\mathbf r_k(t)")
        st.latex(r"\mathbf v'_i(t)=\mathbf v_i(t)-\mathbf v_k(t)")
        st.markdown(
            """
Těleso `k` je proto vždy v počátku. Vzdálenosti mezi dvojicemi těles se tím nemění:
            """
        )
        st.latex(r"|\mathbf r'_i-\mathbf r'_j|=|\mathbf r_i-\mathbf r_j|")
        st.markdown(
            """
Jde tedy o změnu souřadnic, nikoli o změnu fyziky.

### Používání aplikace
1. V levém panelu zvolte těleso, které má být fixováno v pravém grafu.
2. Fyzikální parametry, například hmotnosti, vzdálenosti, délku simulace nebo toleranci řešiče, měňte přímo v levém panelu. Aplikace je přepočítá automaticky při změně hodnoty.
3. Vizuální parametry, například velikost bodů nebo délku stopy, lze měnit bez nové integrace.
4. Tlačítko **Reset** obnoví výchozí hodnoty, ale zachová aktuálně zvolený jazyk.
5. Animaci spouští tlačítko **Spustit** přímo v grafu Plotly.
6. V sekci **Export** lze stáhnout textový protokol a vygenerovat animovaný GIF.

### Zdroje a omezení
Hmotnosti a poloměry planet jsou založené na veřejných tabulkách NASA/JPL Solar System Dynamics. Počáteční dráhy jsou zjednodušené kruhové orbity z aproximovaných planetárních parametrů, nikoli přesná efemerida pro daný den. Pro přesné efemeridy je určen systém JPL Horizons. Tato aplikace je výuková vizualizace, ne profesionální efemeridový nástroj.

Dohledatelné zdroje: NASA/JPL Planetary Physical Parameters, JPL Approximate Positions of the Planets, SciPy `solve_ivp` documentation, Newtonova mechanika bodových hmotností.
            """
        )
    else:
        st.markdown(
            """
This app shows the same Newtonian Solar-System motion in two different coordinate systems.
The left panel is the barycentric view, where the system's center of mass is approximately at rest. The right panel is not a new physical solution; it is the same solution translated into a coordinate frame where the selected body is kept at the origin at every time.

This demonstrates a simple but important point: **the choice of coordinate origin is not a physical claim**. For example, one can draw the Solar System with Earth at the origin. This does not mean that Earth is dynamically privileged or that the Earth-fixed frame is inertial. A body-fixed frame is generally accelerated/non-inertial, so the motion of the other bodies looks more complicated.

### Equations of motion
The app solves Newton's point-mass equations
            """
        )
        st.latex(r"\dot{\mathbf r}_i=\mathbf v_i")
        st.latex(r"\dot{\mathbf v}_i=-\sum_{j\ne i}Gm_j\frac{\mathbf r_i-\mathbf r_j}{\left(|\mathbf r_i-\mathbf r_j|^2+\epsilon^2\right)^{3/2}}")
        st.markdown(
            """
The acceleration calculation is vectorized with NumPy broadcasting, avoiding an explicit double Python loop over all body pairs. The ODE is integrated with `scipy.integrate.solve_ivp` using the DOP853 method. The units are AU, Julian year, and solar mass, so
            """
        )
        st.latex(r"G=4\pi^2\;{\rm AU^3}\,{\rm M_\odot^{-1}}\,{\rm yr^{-2}}")
        st.markdown(
            """
The small softening parameter `ε` only suppresses numerical singularities in extremely close encounters; it is not a physical planet radius.

### Coordinate transformation
If body `k` is chosen as the fixed body, the right panel draws the relative coordinates
            """
        )
        st.latex(r"\mathbf r'_i(t)=\mathbf r_i(t)-\mathbf r_k(t)")
        st.latex(r"\mathbf v'_i(t)=\mathbf v_i(t)-\mathbf v_k(t)")
        st.markdown(
            """
Body `k` is therefore always at the origin. Pairwise distances are unchanged:
            """
        )
        st.latex(r"|\mathbf r'_i-\mathbf r'_j|=|\mathbf r_i-\mathbf r_j|")
        st.markdown(
            """
This is a coordinate change, not a change of physics.

### How to use the app
1. Choose which body should be fixed in the right plot.
2. Change physical parameters such as masses, distances, simulation time, or solver tolerances directly in the sidebar. The app recomputes the solution automatically when the value changes.
3. Visual parameters such as marker sizes or trail length can be changed without reintegrating the equations.
4. **Reset** restores the defaults while preserving the currently selected language.
5. Use the Plotly **Play** button to run the animation.
6. In the **Export** section, download a text protocol or generate an animated GIF.

### Sources and limitations
Planetary masses and radii are based on public NASA/JPL Solar System Dynamics tables. The initial orbits are simplified circular orbits built from approximate planetary parameters, not a date-specific ephemeris. For precision ephemerides, use JPL Horizons. This app is an educational visualization, not a professional ephemeris tool.

Searchable references: NASA/JPL Planetary Physical Parameters, JPL Approximate Positions of the Planets, SciPy `solve_ivp` documentation, Newtonian point-mass mechanics.
            """
        )


# =============================================================================
# Streamlit UI
# =============================================================================

st.set_page_config(page_title="Solar reference frames", layout="wide")
ensure_state()
apply_reset_if_needed()

st.sidebar.selectbox("Language / Jazyk", LANGUAGE_OPTIONS, key="language")
LANG = lang_code()

st.title(tr(LANG, "title"))
st.caption(tr(LANG, "build"))
st.sidebar.caption(tr(LANG, "build"))

st.sidebar.header(tr(LANG, "presets"))
if st.sidebar.button(tr(LANG, "reset"), use_container_width=True, on_click=request_reset):
    st.rerun()

st.sidebar.header(tr(LANG, "reference_body"))
st.sidebar.selectbox(
    tr(LANG, "reference_body"),
    BODY_NAMES,
    key="reference_body",
    format_func=lambda name: body_display_name(name, LANG),
    help=tr(LANG, "reference_help"),
)

# Visual controls are intentionally outside the recompute form.
st.sidebar.header(tr(LANG, "visual"))
st.sidebar.slider(tr(LANG, "trail"), 5, 800, key="trail_frames", step=5)
st.sidebar.checkbox(tr(LANG, "progressive"), key="progressive_trails")
st.sidebar.slider(tr(LANG, "gamma"), 0.05, 0.80, key="size_gamma", step=0.05)
st.sidebar.slider(tr(LANG, "sun_marker"), 2.0, 20.0, key="sun_marker", step=0.5)
st.sidebar.slider(tr(LANG, "planet_min"), 3.0, 14.0, key="planet_min", step=0.5)
st.sidebar.slider(tr(LANG, "planet_max"), 5.0, 25.0, key="planet_max", step=0.5)
st.sidebar.slider(tr(LANG, "max_anim"), 30, 500, key="max_animation_frames", step=10)
st.sidebar.slider(tr(LANG, "frame_duration"), 10, 200, key="frame_duration_ms", step=5)

with st.expander(tr(LANG, "what"), expanded=False):
    render_description(LANG)

st.sidebar.header(tr(LANG, "global"))
st.sidebar.info(tr(LANG, "auto_recompute_note"))
st.sidebar.selectbox(tr(LANG, "displayed_region"), VIEW_OPTIONS, key="view", format_func=lambda v: view_label(v, LANG))
st.sidebar.selectbox(tr(LANG, "axis_mode"), AXIS_MODES, key="axis_mode", format_func=lambda v: axis_mode_label(v, LANG))
st.sidebar.slider(tr(LANG, "view_half_width"), 0.5, 80.0, key="view_half_width", step=0.5)
st.sidebar.slider(tr(LANG, "sim_time"), 0.2, 250.0, key="total_years", step=0.2)
st.sidebar.slider(tr(LANG, "frames"), 60, 1600, key="n_frames", step=20)
st.sidebar.slider(tr(LANG, "max_step_days"), 0.1, 30.0, key="max_step_days", step=0.1)
st.sidebar.slider(tr(LANG, "rtol"), -12.0, -4.0, key="log10_rtol", step=0.5)
st.sidebar.slider(tr(LANG, "atol"), -14.0, -6.0, key="log10_atol", step=0.5)
st.sidebar.slider(tr(LANG, "softening"), -10.0, -3.0, key="log10_softening", step=0.5)

st.sidebar.subheader(tr(LANG, "mass_scaling"))
st.sidebar.slider("Sun: log10(M/M_real)" if LANG == "en" else "Slunce: log10(M/M_real)", -2.0, 2.0, key="sun_mass_log10", step=0.05)
with st.sidebar.expander(tr(LANG, "mass_scaling"), expanded=False):
    for name in PLANET_NAMES:
        st.slider(f"{body_display_name(name, LANG)}: log10(M/M_real)", -3.0, 4.0, key=f"mass_{name}", step=0.05)

with st.sidebar.expander(tr(LANG, "distance_scaling"), expanded=False):
    for name in PLANET_NAMES:
        st.slider(f"{body_display_name(name, LANG)}: a/a_real", 0.10, 5.00, key=f"dist_{name}", step=0.05)

mass_logs = tuple(float(st.session_state[f"mass_{name}"]) for name in PLANET_NAMES)
distance_scales = tuple(float(st.session_state[f"dist_{name}"]) for name in PLANET_NAMES)

with st.spinner(tr(LANG, "spinner")):
    times, frames, velocities, masses, diag = simulate_cached(
        total_years=float(st.session_state["total_years"]),
        n_frames=int(st.session_state["n_frames"]),
        max_step_days=float(st.session_state["max_step_days"]),
        log10_rtol=float(st.session_state["log10_rtol"]),
        log10_atol=float(st.session_state["log10_atol"]),
        log10_softening=float(st.session_state["log10_softening"]),
        sun_mass_log10=float(st.session_state["sun_mass_log10"]),
        planet_mass_log10=mass_logs,
        planet_distance_scale=distance_scales,
    )

ref_idx = BODY_NAMES.index(str(st.session_state["reference_body"]))
frames_shifted = shifted_to_reference(frames, ref_idx)
visible_indices = visible_indices_for_view(str(st.session_state["view"]))
sizes = marker_sizes(
    visible_indices,
    float(st.session_state["size_gamma"]),
    float(st.session_state["sun_marker"]),
    float(st.session_state["planet_min"]),
    float(st.session_state["planet_max"]),
)
axis_limits = axis_range(
    str(st.session_state["axis_mode"]),
    str(st.session_state["view"]),
    float(st.session_state["view_half_width"]),
    distance_scales,
    frames,
    frames_shifted,
    visible_indices,
)

fig = make_reference_frame_figure(
    times=times,
    frames_left=frames,
    frames_right=frames_shifted,
    frame_index=0,
    visible_indices=visible_indices,
    reference_body=str(st.session_state["reference_body"]),
    trail_frames=int(st.session_state["trail_frames"]),
    progressive_trails=bool(st.session_state["progressive_trails"]),
    sizes=sizes,
    axis_limits=axis_limits,
    max_animation_frames=int(st.session_state["max_animation_frames"]),
    frame_duration_ms=int(st.session_state["frame_duration_ms"]),
    lang=LANG,
)
st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
st.caption(tr(LANG, "caption"))
st.caption(tr(LANG, "axis_caption"))

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric(tr(LANG, "current_time"), f"{times[-1]:.2f} yr")
with m2:
    st.metric(tr(LANG, "energy_drift"), f"{diag['energy_drift']:.3e}")
with m3:
    st.metric(tr(LANG, "momentum_cm"), f"{diag['cm_drift']:.3e} AU")
with m4:
    st.metric(tr(LANG, "steps"), f"{diag['nfev']:,}")

if not bool(diag["success"]):
    st.warning(tr(LANG, "warning_solver"))

st.subheader(tr(LANG, "params"))
rows = []
rows.append({tr(LANG, "body"): body_display_name("Sun", LANG), tr(LANG, "mass_scale"): 10.0 ** float(st.session_state["sun_mass_log10"]), tr(LANG, "distance_scale"): 0.0, tr(LANG, "model_mass"): masses[0]})
for i, body in enumerate(BODIES[1:], start=1):
    rows.append({
        tr(LANG, "body"): body_display_name(body, LANG),
        tr(LANG, "mass_scale"): 10.0 ** float(st.session_state[f"mass_{body.name}"]),
        tr(LANG, "distance_scale"): float(st.session_state[f"dist_{body.name}"]),
        tr(LANG, "model_mass"): masses[i],
    })
st.dataframe(rows, hide_index=True, use_container_width=True)

st.subheader(tr(LANG, "export"))
protocol = generate_protocol(
    LANG,
    times,
    frames,
    frames_shifted,
    velocities,
    masses,
    str(st.session_state["reference_body"]),
    diag,
    [10.0 ** float(st.session_state["sun_mass_log10"])] + [10.0 ** m for m in mass_logs],
    [0.0] + list(distance_scales),
)
st.download_button(
    tr(LANG, "download"),
    data=protocol.encode("utf-8"),
    file_name="solar_reference_frame_protocol.txt",
    mime="text/plain",
    use_container_width=True,
)

st.slider(tr(LANG, "gif_frames"), 10, 240, key="gif_frame_count", step=10)
st.slider(tr(LANG, "gif_fps"), 2, 30, key="gif_fps", step=1)
st.caption(tr(LANG, "gif_help"))

if st.button(tr(LANG, "generate_gif"), use_container_width=True):
    with st.spinner(tr(LANG, "generate_gif")):
        gif_bytes = render_reference_frame_gif(
            times=times,
            frames_left=frames,
            frames_right=frames_shifted,
            visible_indices=visible_indices,
            reference_body=str(st.session_state["reference_body"]),
            trail_frames=int(st.session_state["trail_frames"]),
            progressive_trails=bool(st.session_state["progressive_trails"]),
            sizes=sizes,
            axis_limits=axis_limits,
            gif_frame_count=int(st.session_state["gif_frame_count"]),
            gif_fps=int(st.session_state["gif_fps"]),
            lang=LANG,
        )
    st.download_button(
        tr(LANG, "download_gif"),
        data=gif_bytes,
        file_name="solar_reference_frame_animation.gif",
        mime="image/gif",
        use_container_width=True,
    )

st.caption(tr(LANG, "source_note"))
