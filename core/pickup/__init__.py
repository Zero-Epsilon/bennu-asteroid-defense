"""Project 2: weigh-then-lift, mass-adaptive boulder pickup with operator override (Bennu, Nightingale site).

    mass_kf.py   Kalman filter that weighs the gripped boulder from the commanded thrust and the bus position
    safety.py    closed-form safety filter on the bus force (thrust limit at the upper mass bound, descent
                 barrier, gating)
    pointmass.py rigid-body lift model for design studies and tests (no MuJoCo needed)
"""
