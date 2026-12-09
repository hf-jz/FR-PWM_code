"""Equation (20) and equation (21): the two forms of Z_eff, and why the normalisation matters.

Equation (20) counts charge states:

    Z_eff = (n_D + sum_zeta zeta^2 n_C,zeta) / (n_D + sum_zeta zeta n_C,zeta)

Equation (21) is the same quantity written with the impurity fraction:

    Z_eff = 1 + c_Z ( sum zeta^2 f_zeta - sum zeta f_zeta ),   c_Z = n_Z / n_e

The two agree exactly only when the denominator of equation (20) equals n_e, which is what
quasi-neutrality gives when deuterium and the modelled carbon states are the only ions. Using
n_Z/n_D instead of n_Z/n_e keeps the same algebra but loses the normalisation, and the error is
the point of the sentence that follows equation (21) in the text.
"""
import numpy as np

ZETA = np.arange(7)          # C I .. C VII: zeta = 0 .. 6
N_D = 4.0e19                 # m^-3


def zeff_density(n_c):
    """Equation (20), straight from the charge-state densities."""
    return (N_D + np.sum(ZETA ** 2 * n_c)) / (N_D + np.sum(ZETA * n_c))


def zeff_fraction(n_c):
    """Equation (21), from c_Z = n_Z / n_e and the normalised fractions f_zeta."""
    n_z = n_c.sum()
    n_e = N_D + np.sum(ZETA * n_c)          # quasi-neutrality, D + C only
    f = n_c / n_z
    return 1.0 + (n_z / n_e) * (np.sum(ZETA ** 2 * f) - np.sum(ZETA * f))


def main():
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        n_c = rng.uniform(0.0, 2.0e18, size=7)
        if n_c.sum() < 1e11:
            continue
        a, b = zeff_density(n_c), zeff_fraction(n_c)
        worst = max(worst, abs(a - b) / a)
    assert worst < 1e-12, worst
    print("eq.(20) vs eq.(21): max relative difference %.2e over 200 compositions" % worst)

    # the normalisation the text warns about: the same formula with c_Z = n_Z / n_D
    n_c = np.array([1.0e17, 4.0e17, 8.0e17, 6.0e17, 2.0e17, 1.0e17, 0.0e0])
    exact = zeff_density(n_c)
    f = n_c / n_c.sum()
    wrong = 1.0 + (n_c.sum() / N_D) * (np.sum(ZETA ** 2 * f) - np.sum(ZETA * f))
    print("Z_eff = %.4f (eq.20)   %.4f (eq.21)   %.4f (n_Z/n_D normalisation, wrong)"
          % (exact, zeff_fraction(n_c), wrong))
    assert abs(exact - zeff_fraction(n_c)) < 1e-12
    assert wrong > exact, "the wrong normalisation must overstate Z_eff for this composition"

    # a pure-deuterium plasma and a fully stripped carbon plasma, as limits
    assert abs(zeff_density(np.zeros(7)) - 1.0) < 1e-15
    print("limits: no impurity -> 1.000; C VII only -> %.3f"
          % zeff_density(np.array([0, 0, 0, 0, 0, 0, 1e18])))


if __name__ == "__main__":
    main()
