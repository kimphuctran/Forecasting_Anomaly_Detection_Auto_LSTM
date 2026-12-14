"""Five synthetic supply-chain indices with periodic and stochastic dependence."""

import numpy as np

CHANNELS = ("demand", "orders", "shipments", "inventory", "delay")
SPLITS = (0, 5000, 6000, 7000, 10000)
EVENT = 500
# Location and scale are arbitrary. These are illustrative indices, not physical units.
LOCATION = np.array([100., 85., 72., 240., 12.])
SCALE = np.array([8., 7., 6., 16., 1.5])


def normal_process(seed, size, offset=0, stream=0):
    """Return normal indices and the latent shipment component for a paired intervention."""
    rng = np.random.default_rng([seed, stream])
    # Two independent AR(1) drivers start in their stationary distributions.
    drivers = rng.standard_normal((size + 3, 2))
    rho = np.array([.78, .62])
    gain = np.sqrt(1 - rho**2)
    for i in range(1, len(drivers)):
        drivers[i] = rho * drivers[i - 1] + gain * drivers[i]
    flow, supply = drivers.T
    t = np.arange(offset, offset + size) * (2 * np.pi / 100)
    cycle = np.column_stack((
        np.sin(2*t) - 2*np.sin(t),
        .7*np.sin(2*t - .28) - 1.8*np.sin(t - .14),
        .5*np.sin(2*t - .6) - 1.5*np.sin(t - .30),
        1.2*np.sin(t - .8) - .3*np.cos(2*t),
        -.9*np.sin(t - .5) + .25*np.cos(3*t),
    ))
    shipped_flow = .32 * flow[1:-2]
    fluctuations = np.column_stack((
        .34 * flow[3:],
        .36 * flow[2:-1] + .06 * supply[3:],
        shipped_flow + .12 * supply[3:],
        -.18 * flow[:-3] + .28 * supply[2:-1],
        .15 * flow[1:-2] - .26 * supply[3:],
    ))
    noise = rng.normal(0, .13, (size, len(CHANNELS)))
    return LOCATION + SCALE * (cycle + fluctuations + noise), SCALE[2] * shipped_flow


def intervene(normal, shipped_flow, start, kind):
    """Modify a copy only inside the event. The binary label refers to each timestamp."""
    if start < 0 or start + EVENT > len(normal):
        raise ValueError("Event outside the simulated block")
    x = normal.copy()
    y = np.zeros(len(x), dtype=np.int64)
    event = slice(start, start + EVENT)
    y[event] = 1
    if kind in ("oscillation", "half_amplitude"):
        amplitude = 2 if kind == "oscillation" else 1
        angle = np.arange(EVENT)[:, None] * (2 * np.pi / 20)
        delta = -amplitude * np.sin(angle - np.array([0., .45, .90]))
        x[event, :3] += delta * np.array([1., .85, .70]) * SCALE[:3]
    elif kind == "level_shift":
        x[event, 3:] += SCALE[3:] * np.array([-2., 1.5])
    elif kind == "single_channel":
        x[event, 4] += SCALE[4] * 1.5
    elif kind == "dependence_drop":
        # Reverse the flow loading. The marginal distribution within the event
        # is unchanged in law, but its lagged link with orders is disrupted.
        x[event, 2] -= 2 * shipped_flow[event]
    else:
        raise ValueError(f"Unknown intervention {kind!r}")
    return x, y


def waveform(seed):
    """Reference series with one three-channel event over indices 8000 through 8499."""
    base, flow = normal_process(seed, SPLITS[-1])
    return intervene(base, flow, 8000, "oscillation")
