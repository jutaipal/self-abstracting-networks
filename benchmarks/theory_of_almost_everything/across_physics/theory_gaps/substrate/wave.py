"""Independent controls for the 1f673a13 propagator. No SAN imports required."""
import json
import sys
from pathlib import Path
import numpy as np


X, Y = np.indices((64, 64))
initial = np.exp(-((X-12.)**2)/14 - ((Y-32.)**2)/50) * np.exp(1.15j*X)
initial /= np.linalg.norm(initial)
k = 2*np.pi*np.fft.fftfreq(64)
dispersion = (1-np.cos(k))[:, None] + (1-np.cos(k))[None, :]
quadrant = (X >= 24) & (Y >= 32)


def propagate(slits, dt, duration, kick=None, height=25):
    wall = (X >= 24) & (X < 26)
    if slits is None:
        wall[:] = False
    else:
        for y in slits:
            wall &= abs(Y-y) > 1
    half = np.exp(-0.5j*dt*height*wall)
    move = np.exp(-1j*dt*dispersion)
    z = initial.copy()
    assert round(duration/dt)*dt == duration
    for step in range(1, round(duration/dt)+1):
        z = half * np.fft.ifft2(move*np.fft.fft2(half*z))
        if step*dt == kick:
            z[quadrant] *= np.exp(1j*np.pi)
    assert abs(np.linalg.norm(z)-1) < 1e-11
    return z


def mask_test(dt, duration):
    # Bit 0 lower slit, 1 upper, 2 centre. Match three separately computed
    # amplitudes to the identity, then change the physical masks.
    z = np.array([propagate([y for j,y in enumerate((27,37,32)) if i>>j & 1],
                            dt,duration) for i in range(8)])
    lines = z[:,46,:]
    total = np.abs(lines)**2
    sums = np.array([sum((lines[1<<j] for j in range(3) if i>>j & 1),
                         start=np.zeros(64,complex)) for i in range(8)])
    signs = np.array([-1,1,1,-1,1,-1,-1,1])
    normal = total[7].max()
    return dict(max_abs_I3_recombined=float(abs(signs @ (abs(sums)**2)).max()),
                max_abs_I3_masks=float(abs(signs @ total).max()),
                mask_I3_over_peak=float(abs(signs @ total).max()/normal),
                two_single_norm_squared=float(np.sum(abs(z[[1,2]])**2)),
                closed_screen=float(total[0].sum()), two_screen=float(total[3].sum()),
                three_screen=float(total[7].sum()))


def audit():
    out = {}
    for label,slits in [('no_wall',None),('closed',[]),('two',[27,37])]:
        run = {}
        for time in (20,40):
            for kick in (None,4.75,14.0):
                z = propagate(slits,0.25,time,kick)
                p = abs(z)**2
                run[f't{time}_kick{kick}'] = dict(center=float(p[46,32]),
                    screen=float(p[46].sum()),beyond_wall=float(p[26:46].sum()),
                    ratio_to_unkicked=float(p[46,32]) /
                    run[f't{time}_kickNone']['center'] if kick else 1.)
        for dt in (0.25,0.125,0.0625,0.03125):
            z = propagate(slits,dt,20)
            run[str(dt)] = dict(p_x26_through45=float(np.sum(abs(z[26:46])**2)))
        out[label] = run
    z = propagate([27,37],0.25,4.75)
    out['mass_in_pulsed_quadrant'] = float(np.sum(abs(z[quadrant])**2))
    out['expected_ballistic_x_at_t20'] = float(12 + 20*np.sin(1.15))
    out['times'] = {f'dt{dt}_t{time}':mask_test(dt,time)
                    for dt,time in ((.25,20),(.25,40),(.0625,40))}
    # A full onsite step is 2 pi periodic in V*dt. Half steps change sign
    # on the wall. Conjugation cancels except at initial and final time.
    wall = (X>=24)&(X<26)&(abs(Y-27)>1)&(abs(Y-37)>1)
    wrapped = 25 - 2*np.pi/.25
    d = np.where(wall,-1,1)
    diff = propagate([27,37],.25,20) - d*propagate([27,37],.25,20,height=wrapped)
    out['wrapped_barrier'] = dict(height=wrapped, endpoint_difference_norm=float(np.linalg.norm(diff)),
                                  input_sign_change_norm=float(np.linalg.norm(initial-d*initial)))
    assert np.isclose(np.linalg.norm(diff),np.linalg.norm(initial-d*initial),atol=1e-12)
    assert round(out['two']['t20_kick4.75']['center'] /
                 (out['two']['t20_kickNone']['center']+1e-15),5)==.09669
    return out


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(audit(),indent=2)+'\n')
