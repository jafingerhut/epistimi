#! /usr/bin/env python3

import copy

import numpy as np

import relvel3 as rv3


def calculate_u_from_other_quantities(dprime_ltsec, v_fracofc, Tpp_sec,
                                      debug=False):
    assert rv3.magnitude(v_fracofc) <= 1.0
    assert Tpp_sec > 0.0
    # Calculate d from dprime and v
    tmp = rv3.parallel_and_perpendicular_components(dprime_ltsec, v_fracofc)
    dprime_par = tmp['parallel']
    dprime_perp = tmp['perpendicular']
    if debug:
        print(f"----------------------------------------")
        print(f"calculate_u_from_other_quantities")
        print(f"dprime_ltsec={dprime_ltsec}")
        print(f"v_fracofc={v_fracofc}")
        print(f"magnitude(v_fracofc)={rv3.magnitude(v_fracofc)}")
        print(f"Tpp_sec={Tpp_sec}")
        print(f"dprime_par={dprime_par}", flush=True)
        print(f"dprime_perp={dprime_perp}", flush=True)
    gamma_v = rv3.gamma_fracofc(v_fracofc)
    d_ltsec = (dprime_par / gamma_v) + dprime_perp
    if debug:
        print(f"gamma_v={gamma_v}")
        print(f"d_ltsec={d_ltsec}", flush=True)

    # A light-second is a unit of length.  1 light-second is
    # approximately 3*10^8 meters/sec = c.
    # 1 light-second/sec is a speed, equal to c.
    # Thus dividing d_ltsec by T in seconds gives a speed that is in
    # units fracofc.
    a_fracofc = d_ltsec / Tpp_sec

    a_dot_v = np.dot(a_fracofc, v_fracofc)
    if debug:
        print(f"a_fracofc={a_fracofc}")
        print(f"a_dot_v={a_dot_v}", flush=True)
    # In these units, c^2 = 1.
    c_squared = 1.0
    c2_plus_a2 = c_squared + np.dot(a_fracofc, a_fracofc)
    c2_minus_v2 = c_squared - np.dot(v_fracofc, v_fracofc)
    s = (-a_dot_v + np.sqrt((a_dot_v ** 2) + (c2_plus_a2 * c2_minus_v2))) / c2_plus_a2
    u_fracofc = v_fracofc + s * a_fracofc
    if debug:
        print(f"c2_plus_a2={c2_plus_a2}")
        print(f"c2_minus_v2={c2_minus_v2}")
        print(f"s={s}", flush=True)
        print(f"u_fracofc={u_fracofc}", flush=True)
        print(f"magnitude(u_fracofc)={rv3.magnitude(u_fracofc)}", flush=True)

    assert rv3.magnitude(u_fracofc) <= 1.0
    return u_fracofc


# This is identical to calculate_u_from_other_quantities, except u, v
# are in units of meters/sec, and dprime is in units of meters.
def calculate_u_from_other_quantities2(dprime_m, v_msec, Tpp_sec,
                                       debug=False):
    assert rv3.magnitude(v_msec) <= rv3.c
    assert Tpp_sec > 0.0
    # Calculate d from dprime and v
    tmp = rv3.parallel_and_perpendicular_components(dprime_m, v_msec)
    dprime_m_par = tmp['parallel']
    dprime_m_perp = tmp['perpendicular']
    if debug:
        print(f"----------------------------------------")
        print(f"calculate_u_from_other_quantities2")
        print(f"dprime_m={dprime_m}")
        print(f"v_msec={v_msec}")
        print(f"magnitude(v_msec) / c={rv3.magnitude(v_msec)/rv3.c}")
        print(f"Tpp_sec={Tpp_sec}")
        print(f"dprime_m_par={dprime_m_par}", flush=True)
        print(f"dprime_m_perp={dprime_m_perp}", flush=True)
    gamma_v = rv3.gamma_msec(v_msec)
    d_m = (dprime_m_par / gamma_v) + dprime_m_perp
    if debug:
        print(f"gamma_v={gamma_v}")
        print(f"d_m={d_m}", flush=True)

    a_msec = d_m / Tpp_sec

    a_dot_v = np.dot(a_msec, v_msec)
    if debug:
        print(f"a_msec={a_msec}")
        print(f"a_dot_v={a_dot_v}", flush=True)
    c_squared = rv3.c * rv3.c
    c2_plus_a2 = c_squared + np.dot(a_msec, a_msec)
    c2_minus_v2 = c_squared - np.dot(v_msec, v_msec)
    s = (-a_dot_v + np.sqrt((a_dot_v ** 2) + (c2_plus_a2 * c2_minus_v2))) / c2_plus_a2
    u_msec = v_msec + s * a_msec
    if debug:
        print(f"c2_plus_a2={c2_plus_a2}")
        print(f"c2_minus_v2={c2_minus_v2}")
        print(f"s={s}", flush=True)
        print(f"u_msec={u_msec}", flush=True)
        print(f"magnitude(u_msec)/c={rv3.magnitude(u_msec)/rv3.c}", flush=True)

    return u_msec


def eqn_1_error(u_fracofc, v_fracofc, dprime_ltsec, Tpp_sec, debug=False):
    assert rv3.magnitude(u_fracofc) <= 1.0
    assert rv3.magnitude(v_fracofc) <= 1.0
    gamma_u = rv3.gamma_fracofc(u_fracofc)
    if debug:
        print(f"----------------------------------------", flush=True)
        print(f"eqn_1_error:")
        print(f"u_fracofc={u_fracofc}", flush=True)
        print(f"v_fracofc={v_fracofc}", flush=True)
        print(f"gamma_u={gamma_u}", flush=True)
    T_sec = gamma_u * Tpp_sec
    if debug:
        print(f"T_sec={T_sec}", flush=True)
    tmp = rv3.parallel_and_perpendicular_components(dprime_ltsec, v_fracofc)
    dprime_par = tmp['parallel']
    dprime_perp = tmp['perpendicular']
    if debug:
        print(f"dprime_par={dprime_par}", flush=True)
        print(f"dprime_perp={dprime_perp}", flush=True)
    gamma_v = rv3.gamma_fracofc(v_fracofc)
    d_ltsec = (dprime_par / gamma_v) + dprime_perp
    lhs = u_fracofc - v_fracofc
    rhs = d_ltsec / T_sec
    diff = rv3.abs_diff(lhs, rhs)
    if debug:
        print(f"gamma_v={gamma_v}", flush=True)
        print(f"d_ltsec={d_ltsec}", flush=True)
        print(f"u_fracofc - v_fracofc={lhs}", flush=True)
        print(f"d_ltsec / T_sec={rhs}", flush=True)
        print(f"diff={diff}", flush=True)
    ret = {'lhs_desc': 'u - v',
           'lhs_val': lhs,
           'rhs_desc': 'dprime / T',
           'rhs_val': rhs,
           'difference': diff}
    return ret


def check_calculate_u_from_other_quantities(test_case):
    dprime_ltsec = test_case['dprime_ltsec']
    v_fracofc = test_case['v_fracofc']
    Tpp_sec = test_case['Tpp_sec']

    u_fracofc = calculate_u_from_other_quantities(dprime_ltsec, v_fracofc,
                                                  Tpp_sec)
    data = eqn_1_error(u_fracofc, v_fracofc, dprime_ltsec, Tpp_sec)
    lhs_desc = data['lhs_desc']
    rhs_desc = data['rhs_desc']
    err = data['difference']
    results = [f"{lhs_desc}={data['lhs_val']}",
               f"{rhs_desc}={data['rhs_val']}"]
    test_passed = (err <= 0.0001)
    return rv3.normal_ret_dict(test_passed, dprime_ltsec, v_fracofc, err,
                               results, lhs_desc, rhs_desc)


def check_calculate_u_from_other_quantities2(test_case):
    dprime_m = test_case['dprime_m']
    v_msec = test_case['v_msec']
    Tpp_sec = test_case['Tpp_sec']

    u_msec = calculate_u_from_other_quantities2(dprime_m, v_msec, Tpp_sec)
    data = eqn_1_error(u_msec / rv3.c, v_msec / rv3.c, dprime_m / rv3.c,
                       Tpp_sec)
    lhs_desc = data['lhs_desc']
    rhs_desc = data['rhs_desc']
    err = data['difference']
    results = [f"{lhs_desc}={data['lhs_val']}",
               f"{rhs_desc}={data['rhs_val']}"]
    test_passed = (err <= 0.0001)
    return rv3.normal_ret_dict(test_passed, dprime_m, v_msec, err,
                               results, lhs_desc, rhs_desc)


def calculate_v_from_other_quantities(dprime_ltsec, u_fracofc, Tpp_sec,
                                      debug=False):
    assert rv3.magnitude(u_fracofc) <= 1.0
    assert Tpp_sec > 0.0
    if debug:
        print(f"----------------------------------------")
        print(f"calculate_v_from_other_quantities")
        print(f"dprime_ltsec={dprime_ltsec}")
        print(f"u_fracofc={u_fracofc}")
        print(f"magnitude(u_fracofc)={rv3.magnitude(u_fracofc)}")
        print(f"Tpp_sec={Tpp_sec}")
    # A light-second is a unit of length.  1 light-second is
    # approximately 3*10^8 meters/sec = c.
    # 1 light-second/sec is a speed, equal to c.
    # Thus dividing d_ltsec by T in seconds gives a speed that is in
    # units fracofc.
    gamma_u = rv3.gamma_fracofc(u_fracofc)
    T_sec = gamma_u * Tpp_sec
    a_fracofc = dprime_ltsec / T_sec
    u_minus_a_fracofc = u_fracofc - a_fracofc
    if rv3.magnitude(u_minus_a_fracofc) < 0.0000001:
        # u is pretty much equal to a.  Unique solution is v_fracofc =
        # 0
        v_fracofc = np.array([0.0, 0.0, 0.0])
        return v_fracofc
    n = u_minus_a_fracofc / rv3.magnitude(u_minus_a_fracofc)
    U = np.dot(u_fracofc, n)
    D = np.dot(a_fracofc, n)
    # In these units, c^2 = 1.
    c_squared = 1.0
    c2_plus_D2 = c_squared + (D*D)
    c2_minus_U2 = c_squared - (U*U)
    s = ((U*D) + np.sqrt((U*D)**2.0 + (c2_plus_D2 * c2_minus_U2))) / c2_plus_D2
    x = U - (s * D)
    v_fracofc = x * n
    if debug:
        print(f"a_fracofc={a_fracofc}")
        print(f"n={n}")
        print(f"U={U}")
        print(f"D={D}")
        print(f"s={s}")
        print(f"x={x}")
        print(f"v_fracofc={v_fracofc}", flush=True)
    assert rv3.magnitude(v_fracofc) <= 1.0
    return v_fracofc


def calculate_other_measurements_from_core_measurements(
        dprime_ltsec, u_fracofc, v_fracofc, Tpp_sec, debug=False):
    ret = {}
    gamma_u = rv3.gamma_fracofc(u_fracofc)
    gamma_v = rv3.gamma_fracofc(v_fracofc)

    ##############################
    # measurements in unprimed frame, i.e. at rest relative to E

    # Calculate d from dprime and v
    tmp = rv3.parallel_and_perpendicular_components(dprime_ltsec, v_fracofc)
    dprime_par = tmp['parallel']
    dprime_perp = tmp['perpendicular']
    d_ltsec = (dprime_par / gamma_v) + dprime_perp
    ret["d"] = d_ltsec

    # E's clock runs gamma_u times faster than C's
    T_sec = gamma_u * Tpp_sec
    ret["T"] = T_sec

    ##############################
    # measurements in primed frame, i.e. at rest relative to A, B

    Tprime_sec = T_sec / gamma_v
    ret["T'"] = Tprime_sec
    # velocity of C
    uprime_fracofc = rv3.subtract(rv3.c * u_fracofc, rv3.c * v_fracofc) / rv3.c
    ret["u'"] = uprime_fracofc

    ##############################
    # measurements in double-primed frame, i.e. at rest relative to C
    # This is calculated by length-contracting d' in the direction u'
    # = u ominus v, by factor gamma_{u'}.
    # Note: It is _not_ done by "Lorentz-expanding" D along direction
    # of vector u by factor gamma_u.
    gamma_uprime = rv3.gamma_fracofc(uprime_fracofc)
    tmp = rv3.parallel_and_perpendicular_components(dprime_ltsec,
                                                    uprime_fracofc)
    d_par = tmp['parallel']
    d_perp = tmp['perpendicular']
    # Note that we multiply the parallel component of d by gamma_u,
    # not divide.  The rod is length-contracted in E's frame, so
    # "length-expanded" (relative to E's frame) in C's frame.
    dpp_ltsec = (d_par / gamma_uprime) + d_perp
    ret["d''"] = dpp_ltsec

    return ret


def check_calculate_v_from_other_quantities(test_case):
    dprime_ltsec = test_case['dprime_ltsec']
    u_fracofc = test_case['u_fracofc']
    Tpp_sec = test_case['Tpp_sec']

    v_fracofc = calculate_v_from_other_quantities(dprime_ltsec, u_fracofc,
                                                  Tpp_sec)
    data = eqn_1_error(u_fracofc, v_fracofc, dprime_ltsec, Tpp_sec)
    lhs_desc = data['lhs_desc']
    rhs_desc = data['rhs_desc']
    err = data['difference']
    results = [f"{lhs_desc}={data['lhs_val']}",
               f"{rhs_desc}={data['rhs_val']}"]
    test_passed = (err <= 0.0001)
    return rv3.normal_ret_dict(test_passed, dprime_ltsec, u_fracofc, err,
                               results, lhs_desc, rhs_desc)


def main():
    v3 = np.array([0.9, 0.1, 0.0])
    v3 = 0.9999 * (v3 / rv3.magnitude(v3))
    test_cases = [
        {'dprime_ltsec': np.array([0.01, 0.0, 0.0]),
         'v_fracofc': np.array([0.0, 0.5, 0.0]),
         'Tpp_sec': 0.1,
         },
        {'dprime_ltsec': np.array([0.9, 0.0, 0.0]),
         'v_fracofc': np.array([0.0, 0.1, 0.0]),
         'Tpp_sec': 0.01,
         },
        {'dprime_ltsec': np.array([0.9, 0.0, 0.0]),
         'v_fracofc': v3,
         'Tpp_sec': 0.01,
         },
    ]
    rv3.run_test_cases(test_cases, check_calculate_u_from_other_quantities,
                       verbose=True)
    test_cases_given_u = []
    for t in test_cases:
        tcopy = copy.deepcopy(t)
        tcopy['u_fracofc'] = tcopy['v_fracofc']
        del tcopy['v_fracofc']
        test_cases_given_u.append(tcopy)
    rv3.run_test_cases(test_cases_given_u,
                       check_calculate_v_from_other_quantities,
                       verbose=True)

#    v3 = np.array([0.9, 0.1, 0.0])
#    v3 = rv3.c * 0.9999 * (v3 / rv3.magnitude(v3))
#    test_cases2 = [
#        {'dprime_m': rv3.c * np.array([0.01, 0.0, 0.0]),
#         'v_msec': rv3.c * np.array([0.0, 0.5, 0.0]),
#         'Tpp_sec': 0.1,
#         },
#        {'dprime_m': rv3.c * np.array([0.9, 0.0, 0.0]),
#         'v_msec': rv3.c * np.array([0.0, 0.1, 0.0]),
#         'Tpp_sec': 0.01,
#         },
#        {'dprime_m': rv3.c * np.array([0.9, 0.0, 0.0]),
#         'v_msec': v3,
#         'Tpp_sec': 0.01,
#         },
#    ]
#    rv3.run_test_cases(test_cases2, check_calculate_u_from_other_quantities2,
#                       verbose=True)


if __name__ == "__main__":
    main()
