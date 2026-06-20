# Solar-System reference-frame Streamlit app

This Streamlit application visualizes the same Newtonian Solar-System solution in two coordinate frames:

- left panel: barycentric/inertial-like Newtonian coordinates,
- right panel: the same solution translated so that a user-selected body is fixed at the origin.

The purpose is educational: it demonstrates that one can draw the Solar System with the Sun, Earth, or any other planet at the coordinate origin. This is a change of reference frame, not a change of physics and not a claim that the selected body is dynamically privileged.

## Files

```text
app.py
requirements.txt
README.md
```

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. In Streamlit Community Cloud, create a new app from that repository.
4. Set the main file path to `app.py`.
5. Deploy.

## Model summary

The app solves the Newtonian N-body equations in units AU, Julian year, and solar mass:

```text
G = 4*pi^2 AU^3 / (M_sun yr^2)
```

The acceleration calculation is vectorized with NumPy broadcasting. The ODE is integrated with SciPy `solve_ivp` using the DOP853 method.

The right panel is not an independent integration. It is the coordinate transformation

```text
r'_i(t) = r_i(t) - r_ref(t)
v'_i(t) = v_i(t) - v_ref(t)
```

where `ref` is the selected body fixed in the right panel.

## Notes

- English/Czech interface.
- Reset preserves the selected language.
- Physical parameters are changed through `Apply and recompute`.
- Visual parameters can be changed without reintegrating the ODE.
- The initial orbits are simplified circular orbits, not date-specific JPL Horizons ephemerides.
