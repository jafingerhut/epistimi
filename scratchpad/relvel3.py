#! /usr/bin/env python3

import numpy as np
import random
import warnings

c=299792458.0


# v_msec must be a vector with magnitude in units of meters/sec
def gamma_msec(v_msec):
    v2 = np.dot(v_msec, v_msec)
    return 1.0 / np.sqrt(1.0 - v2 / c**2)


# v_fracofc must be a vector with magnitude that is a fraction of
# speed of light c
def gamma_fracofc(v_fracofc):
    if magnitude(v_fracofc) > 1.0:
        print(f"gamma_fracofc: v_fracofc={v_fracofc}", flush=True)
        import traceback
        traceback.print_stack()
    v2 = np.dot(v_fracofc, v_fracofc)
    return 1.0 / np.sqrt(1.0 - v2)


# beta must be a real number, not a vector, in units of a fraction of
# the speed of light c
def gamma_ofbeta(beta):
    return 1.0 / np.sqrt(1.0 - beta**2)


def magnitude(v):
    return np.sqrt(np.dot(v, v))


global_made_RuntimeWarning_an_exception = False
global_num_arccos_fixups = 0
global_num_RuntimeWarnings = 0

def angle_between_vectors_rad(v1, v2):
    global global_made_RuntimeWarning_an_exception
    if not global_made_RuntimeWarning_an_exception:
        warnings.simplefilter('error', category=RuntimeWarning)
        global_made_RuntimeWarning_an_exception = True
    mag1 = magnitude(v1)
    mag2 = magnitude(v2)
    dotp = np.dot(v1, v2)
    cos = dotp/(mag1 * mag2)
    if cos > 1.0:
        # Occasionally the calculations above give a number just
        # slightly larger than 1.0 for parallel vectors.  Allow for
        # this, with a very small error tolerance.
        if cos < 1.000000001:
            global global_num_arccos_fixups
            global_num_arccos_fixups += 1
            cos = 1.0
    try:
        angle_rad = np.arccos(cos)
    except RuntimeWarning as e:
        global global_num_RuntimeWarnings
        global_num_RuntimeWarnings += 1
        print("angle_between_vectors_rad arccos RuntimeWarning v1=%s v2=%s"
              " dotp=%s mag1=%s mag2=%s cos=%s angle_rad=%s"
              "" % (v1, v2, dotp, mag1, mag2, cos, angle_rad))
        raise
    return angle_rad


# Calculate and return vB \oplus u
# This is done according to one of 3 equations, all 3 proven
# algebraically to give the same result, in the Appendix section
# titled "Relativistic velocity addition in 3 dimensions" in my
# scratchpad document.
# vB, u expected to have magnitude in range 0 to c,
# and return value is same.
# NOT relativistic magnitudes where 1 means c.
def add(vB, u):
    normvB2 = np.dot(vB, vB)
    vB_dot_u = np.dot(vB, u)
    gamma_B = gamma_msec(vB)
    factor = 1.0 / (gamma_B * (1.0 + vB_dot_u / (c**2)))
    return factor * (u + (((gamma_B-1) * vB_dot_u / normvB2) + gamma_B) * vB)


def parallel_and_perpendicular_components(u, v):
    """Return parallel (u_par) and perpendicular (u_perp) components
    of vector u relative to another vector v.  They sum to u, and
    u_perp is perpendicular to v, i.e. u_perp cross v = 0."""
    u_dot_v = np.dot(u, v)
    normv2 = np.dot(v, v)
    u_parallel = (u_dot_v / normv2) * v
    u_perpendicular = u - u_parallel
    return {'parallel': u_parallel,
            'perpendicular': u_perpendicular}


def rod_lorentz_contracted(r_meters, v_meters_per_sec):
    """Given a thin rod with direction and length given by vector r,
    and a relative velocity v to an observer, return a vector with the
    Lorentz length contraction of the rod moving at velocity v taken
    into account."""
    components = parallel_and_perpendicular_components(r_meters,
                                                       v_meters_per_sec)
    gamma = gamma_msec(v_meters_per_sec)
    r_prime = (components['parallel'] / gamma) + components['perpendicular']
    return r_prime


# Calculate and return vA \ominus vB
# This is done by calculating the parallel and perpendicular
# comoponents of the relativistic velocity difference, then adding
# those two vectors together.  You can find equations for this in the
# Appendix section titled "Relativistic velocity addition in 3
# dimensions" in my scratchpad document.
# vA, vB expected to have magnitude in range 0 to c,
# and return value is same.
# NOT relativistic magnitudes where 1 means c.
def subtract(vA_msec, vB_msec):
    vA_dot_vB = np.dot(vA_msec, vB_msec)
    normvB2 = np.dot(vB_msec, vB_msec)
    gamma_B = gamma_msec(vB_msec)
    vA_parallel = (vA_dot_vB / normvB2) * vB_msec
    vA_perp = vA_msec - vA_parallel
    denom = 1 - (vA_dot_vB / (c**2))
    u_prime_parallel = (vA_parallel - vB_msec) / denom
    u_prime_perp = (vA_perp / gamma_B) / denom
    return u_prime_parallel + u_prime_perp



# Given a vector v with magnitude in units of meters/sec, check if its
# magnitude is less than c.  If so, return it.  Otherwise, return a
# vector in the same direction with a random magnitude in the range
# [0, c).
def random_rescale_if_faster_than_c(v, verbose=False):
    mag1 = magnitude(v)
    if mag1 < c:
        return v
    new_beta = random.random()
    v = (v / mag1) * c * new_beta
    mag2 = magnitude(v)
    if verbose:
        print(f"|v|={mag1} >= c, rescaling it so its direction is same, but its magnitude is a uniform random value in the range [0,c) mag2={mag2}")
    if mag2 >= c:
        print(f"BUG in program.  New magnitude after rescaling is > c.  v={v} mag2={mag2}")
        sys.exit(1)
    return v


def abs_diff(u, v):
    diff = u - v
    err = np.dot(diff, diff)
    return err


def normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc):
    if test_passed:
        cmpop = "=="
    else:
        cmpop = "!="
    ret = {'pass': test_passed,
           'lhs_desc': lhs_desc,
           'rhs_desc': rhs_desc,
           'msg': f"u={u/c} v={v/c} {lhs_desc} {cmpop} {rhs_desc}, err={err}",
           'results': results}
    return ret


def check_add_commutative(test_case):
    u = test_case['vA']
    v = test_case['vB']

    sum1 = add(u, v)
    lhs_desc = "u oplus v"

    sum2 = add(v, u)
    rhs_desc = "v oplus u"

    err = abs_diff(sum1, sum2)
    results = [f"{lhs_desc}={sum1/c}",
               f"{rhs_desc}={sum2/c}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_subtract_sort_of_commutative(test_case):
    u = test_case['vA']
    v = test_case['vB']

    diff1 = subtract(u, v)
    lhs_desc = "u ominus v"

    diff2 = - subtract(v, u)
    rhs_desc = "v ominus u"

    err = abs_diff(diff1, diff2)
    results = [f"{lhs_desc}={diff1/c}",
               f"{rhs_desc}={diff2/c}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_0_minus_a_negates(test_case):
    u = test_case['vA']

    diff1 = subtract(np.array([0.0, 0.0, 0.0]), u)
    lhs_desc = "0 ominus u"

    rhs_desc = "-u"

    # Not used, except for call to normal_ret_dict
    v = np.array([0.0, 0.0, 0.0])

    err = abs_diff(diff1, -u)
    results = [f"{lhs_desc}={diff1/c}",
               f"{rhs_desc}={-u/c}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_a_plus_b_minus_a_left_assoc(test_case):
    u = test_case['vA']
    v = test_case['vB']

    val = subtract(add(u, v), u)
    lhs_desc = "(u oplus v) ominus u"

    rhs_desc = "v"

    err = abs_diff(val, v)
    results = ["(u oplus v) ominus u=%s" % (val/c)]
    results = [f"{lhs_desc}={val/c}",
               f"{rhs_desc}={v/c}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_a_plus_b_minus_a_right_assoc(test_case):
    u = test_case['vA']
    v = test_case['vB']

    val = add(u, subtract(v, u))
    lhs_desc = "u oplus (v ominus u)"

    rhs_desc = "v"

    err = abs_diff(val, v)
    results = [f"{lhs_desc}={val/c}",
               f"{rhs_desc}={v}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_alternate_method_to_calculate_u_ominus_v(test_case):
    u = test_case['vA']
    v = test_case['vB']

    # Method 1: straightforward way
    diff_vec = subtract(u, v)
    diff_beta_method1 = magnitude(diff_vec) / c
    lhs_desc = "alternate method to calculate |u ominus v|"

    # Method 2: A way I found with a lot of by-hand algebraic
    # manipulation, that I am suspicious whether I made any mistakes.
    beta_vec_u = u / c
    beta_vec_v = v / c
    beta_u2 = np.dot(beta_vec_u, beta_vec_u)
    beta_v2 = np.dot(beta_vec_v, beta_vec_v)
    theta_rad = angle_between_vectors_rad(u, v)
    sin_theta2 = np.sin(theta_rad)**2
    K = 1.0 - (np.dot(u, v) / (c**2))
    beta_diff_vec = beta_vec_u - beta_vec_v
    beta_diff_mag2 = np.dot(beta_diff_vec, beta_diff_vec)
    F2 = beta_diff_mag2 - (beta_u2 * beta_v2 * sin_theta2)
    diff_beta_method2 = np.sqrt(F2 / (K**2))
    rhs_desc = "|u ominus v|"

    err = abs_diff(diff_beta_method1, diff_beta_method2)
    results = [f"diff_beta_method1={diff_beta_method1}",
               f"diff_beta_method2={diff_beta_method2}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_magnitude_u_ominus_v_equals_magnitude_v_ominus_u(test_case):
    u = test_case['vA']
    v = test_case['vB']

    diff1_vec = subtract(u, v)
    diff1_mag = magnitude(diff1_vec)
    lhs_desc = "|u ominus v|"

    diff2_vec = subtract(v, u)
    diff2_mag = magnitude(diff2_vec)
    rhs_desc = "|v ominus u|"

    err = abs_diff(diff1_mag, diff2_mag)
    results = [f"{lhs_desc}={diff1_mag}",
               f"{rhs_desc}={diff2_mag}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_u_oplus_v_equals_v_oplus_u(test_case):
    u = test_case['vA']
    v = test_case['vB']

    sum1_vec = add(u, v)
    sum1_mag = magnitude(sum1_vec)
    lhs_desc = "|u oplus v|"

    sum2_vec = add(v, u)
    sum2_mag = magnitude(sum2_vec)
    rhs_desc = "|v oplus u|"

    err = abs_diff(sum1_mag, sum2_mag)
    results = [f"{lhs_desc}={sum1_mag}",
               f"{rhs_desc}={sum2_mag}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_a_plus_minus_b_magnitude_equals_a_minus_b(test_case):
    u = test_case['vA']
    v = test_case['vB']

    sum1_vec = add(u, -v)
    sum1_mag = magnitude(sum1_vec)
    lhs_desc = "|u oplus (-v)|"

    sum2_vec = subtract(u, v)
    sum2_mag = magnitude(sum2_vec)
    rhs_desc = "|u ominus v|"

    err = abs_diff(sum1_mag, sum2_mag)
    results = [f"{lhs_desc}={sum1_mag}",
               f"{rhs_desc}={sum2_mag}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_a_minus_b_equals_minusb_plus_a(test_case):
    u = test_case['vA']
    v = test_case['vB']

    sum1_vec = subtract(u, v)
    lhs_desc = "u ominus v"

    sum2_vec = add(-v, u)
    rhs_desc = "(-v) oplus u"

    err = abs_diff(sum1_vec, sum2_vec)
    results = [f"{lhs_desc}={sum1_vec/c}",
               f"{rhs_desc}={sum2_vec/c}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_3d_quantity_a_oplus_b_ominus_a_equals_b(test_case):
    u = test_case['vA']
    v = test_case['vB']

    vec1 = subtract(add(u, v), u)
    lhs_desc = "(u oplus v) ominus u"

    rhs_desc = "v"

    err = abs_diff(vec1, v)
    results = [f"{lhs_desc}={vec1/c}",
               f"{rhs_desc}={v/c}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_3d_quantity_a_oplus_b_ominus_b_equals_a(test_case):
    u = test_case['vA']
    v = test_case['vB']

    vec1 = subtract(add(u, v), v)
    lhs_desc = "(u oplus v) ominus v"

    rhs_desc = "u"

    err = abs_diff(vec1, u)
    results = [f"{lhs_desc}={vec1/c}",
               f"{rhs_desc}={v/c}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def check_3d_quantity_a_oplus_b_ominus_quantity_b_oplus_a_equals_0(test_case):
    u = test_case['vA']
    v = test_case['vB']

    vec1 = subtract(add(u, v), add(v, u))
    lhs_desc = "(u oplus v) ominus (v oplus u)"

    zero_vec = subtract(v, v)
    rhs_desc = "0"

    err = abs_diff(vec1, zero_vec)
    results = [f"{lhs_desc}={vec1/c}",
               f"{rhs_desc}={zero_vec/c}"]
    test_passed = (err <= 0.0001)
    return normal_ret_dict(test_passed, u, v, err, results, lhs_desc, rhs_desc)


def run_test_cases(test_cases, check_fn, verbose=False):
    if verbose:
        print("")
    good = 0
    desc_str = None
    for test_case in test_cases:
        ret = check_fn(test_case)
        if desc_str is None:
            desc_str = f"{ret['lhs_desc']} == {ret['rhs_desc']}"
        if ret['pass']:
            good += 1
        if verbose:
            print("--------------------")
            print(ret['msg'])
            for s in ret['results']:
                print(s)
    result = "YES"
    if good < len(test_cases):
        result = "NO (%d good out of %d)" % (good, len(test_cases))
    if verbose:
        print("----------------------------------------")
    print("Test: %s" % (desc_str))
    print("-> Result: %s" % (result))


def main():
    verbose = False
    test_cases = [
        {'vA': c * np.array([0.0, -0.3, 0.0]),
         'vB': c * np.array([0.0,  0.5, 0.0])
         },
        {'vA': c * np.array([0.1, 0.0, 0.0]),
         'vB': c * np.array([0.0, 0.1, 0.0])
         },
        {'vA': c * np.array([0.6, 0.0, 0.0]),
         'vB': c * np.array([0.5, 0.2, 0.0])
         },
        {'vA': c * np.array([0.5, 0.0, 0.0]),
         'vB': c * np.array([0.0, 0.5, 0.0])
         },
        {'vA': c * np.array([ 0.4,  0.2, 0.0]), # B at 0.4c
         'vB': c * np.array([-0.1, -0.3, 0.0])  # C at -0.1c
         },
        {'vA': c * np.array([ 0.9, 0.1, 0.1]),
         'vB': c * np.array([-0.4, 0.7, 0.2])
         },
        {'vA': c * np.array([0.4, 0.1, 0.0]),
         'vB': c * np.array([0.2, 0.3, 0.0])
         },
    ]
    run_test_cases(test_cases,
                   check_add_commutative,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_subtract_sort_of_commutative,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_0_minus_a_negates,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_a_plus_b_minus_a_left_assoc,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_a_plus_b_minus_a_right_assoc,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_alternate_method_to_calculate_u_ominus_v,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_magnitude_u_ominus_v_equals_magnitude_v_ominus_u,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_u_oplus_v_equals_v_oplus_u,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_a_plus_minus_b_magnitude_equals_a_minus_b,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_a_minus_b_equals_minusb_plus_a,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_3d_quantity_a_oplus_b_ominus_a_equals_b,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_3d_quantity_a_oplus_b_ominus_b_equals_a,
                   verbose=verbose)
    run_test_cases(test_cases,
                   check_3d_quantity_a_oplus_b_ominus_quantity_b_oplus_a_equals_0,
                   verbose=verbose)



if __name__ == "__main__":
    main()
