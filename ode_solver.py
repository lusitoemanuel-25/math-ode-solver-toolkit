"""
ODE Solver Toolkit - Differential Equations (GSU 07312)
Arusha Technical College | BCS2 (NTA Level 7-2)

Modules:
  - Part A: First-order ODEs (symbolic solve, substitution check, verification)
  - Part B: Second-order constant-coefficient ODEs (characteristic roots & case)
  - Part C: Newton's Law of Cooling (analytical + custom Euler & RK4 + plot/error)
  - Part D: Laplace Transform IVP (y'' + 3y' + 2y = 2, y(0)=0, y'(0)=0)
  - Part E: Menu-driven CLI, input validation, test suite & graph exports
"""
# The math functions need several inputs and variables, so allow them.
# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
# Pylint wrongly reports sp.Function("y")(x) as not callable.
# pylint: disable=not-callable

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

OUTPUT_DIR = Path("outputs")

# Errors that SymPy commonly raises for bad or unsolvable input
MATH_ERRORS = (
    sp.SympifyError,
    TypeError,
    ValueError,
    SyntaxError,
    AttributeError,
    NotImplementedError,
    ZeroDivisionError,
    OverflowError,
)


def ensure_output_dir() -> Path:
    """Create the output folder if needed and return its path."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    return OUTPUT_DIR


def prompt_float(label: str, allow_zero: bool = True, positive_only: bool = False) -> float:
    """Ask the user for a number until the input is valid."""
    while True:
        raw = input(f"{label}: ").strip()
        try:
            val = float(raw)
        except ValueError:
            print("Invalid input: please enter a numeric value.")
            continue
        if not np.isfinite(val):
            print("Invalid input: value must be finite.")
            continue
        if positive_only and val <= 0:
            print("Invalid input: value must be greater than 0.")
            continue
        if not allow_zero and val == 0:
            print("Invalid input: value cannot be 0.")
            continue
        return val


def prompt_expr(label: str, symbols_dict: dict) -> sp.Expr:
    """Ask the user for a math expression until SymPy can read it."""
    while True:
        raw = input(f"{label}: ").strip()
        try:
            expr = sp.sympify(raw, locals=symbols_dict)
            if not isinstance(expr, sp.Expr):
                raise ValueError("Expression is not valid.")
            return expr
        except MATH_ERRORS as exc:
            print(f"Invalid expression ({exc}). Use ^ or ** for powers, e.g. x**2 or exp(-x).")


# ==============================================================================
# PART A: First-Order Differential Equations
# ==============================================================================
def solve_first_order(ode_type: str, rhs_expr: sp.Expr, x0: float, y0: float, method_note: str):
    """Solve dy/dx = f(x, y) with y(x0) = y0 and check the answer."""
    x = sp.Symbol("x", real=True)
    y = sp.Function("y")(x)
    eq = sp.Eq(sp.Derivative(y, x), rhs_expr)

    general_sol = sp.dsolve(eq, y)
    # Some ODEs have more than one solution branch, so always work with a list
    branches = general_sol if isinstance(general_sol, list) else [general_sol]

    particular_expr = None
    for branch in branches:
        constants = list(branch.rhs.free_symbols - {x})
        if not constants:
            continue
        c = constants[0]
        for c_value in sp.solve(sp.Eq(branch.rhs.subs(x, x0), y0), c):
            candidate = sp.simplify(branch.rhs.subs(c, c_value))
            if abs(sp.N(candidate.subs(x, x0) - y0)) < 1e-9:
                particular_expr = candidate
                break
        if particular_expr is not None:
            break

    # Substitution check: d/dx(y_part) - f(x, y_part) should be 0
    check_residual = None
    if particular_expr is not None:
        check_residual = sp.simplify(
            sp.diff(particular_expr, x) - rhs_expr.subs(y, particular_expr)
        )

    return {
        "type": ode_type,
        "method": method_note,
        "ode": eq,
        "general": general_sol,
        "particular": particular_expr,
        "residual": check_residual,
    }


def part_a_menu():
    """Run the Part A menu."""
    print("\n--- Part A: First-Order ODE Solver ---")
    print("1. Preset 1: Separable — dy/dx = -2*x*y, y(0) = 3")
    print("2. Preset 2: Linear    — dy/dx + 2*y = 4*exp(-x), y(0) = 1")
    print("3. Custom dy/dx = f(x, y)")
    choice = input("Select option (1-3): ").strip()

    x = sp.Symbol("x", real=True)
    y = sp.Function("y")(x)

    if choice == "1":
        res = solve_first_order("Separable", -2 * x * y, 0, 3, "Separation of variables")
    elif choice == "2":
        res = solve_first_order(
            "First-order linear",
            4 * sp.exp(-x) - 2 * y,
            0,
            1,
            "Integrating factor mu(x)=exp(2x)",
        )
    elif choice == "3":
        ode_type = input("ODE type (e.g. Separable, Linear): ").strip() or "First-order ODE"
        method_note = input("Method used: ").strip() or "Symbolic / analytical method"
        rhs_expr = prompt_expr("Enter RHS f(x, y) in terms of x and y", {"x": x, "y": y})
        x0 = prompt_float("Initial x0")
        y0 = prompt_float("Initial y0")
        res = solve_first_order(ode_type, rhs_expr, x0, y0, method_note)
    else:
        print("Unsupported option for Part A.")
        return

    print(f"Type: {res['type']} | Method: {res['method']}")
    print(f"ODE: {res['ode']}")
    print(f"General solution: {res['general']}")
    print(f"Particular solution: y(x) = {res['particular']}")
    print(f"Substitution check (dy/dx - f(x,y)): {res['residual']}")


# ==============================================================================
# PART B: Second-Order Constant-Coefficient ODEs
# ==============================================================================
def solve_second_order_cc(a: float, b: float, c: float, f_expr: sp.Expr, y0: float, yp0: float):
    """Solve ay'' + by' + cy = f(x) with y(0) = y0 and y'(0) = yp0."""
    if a == 0:
        raise ValueError("Coefficient 'a' must be non-zero for a second-order ODE.")

    # Turn decimals such as 0.2 into exact fractions so repeated roots are detected
    a, b, c, y0, yp0 = (sp.nsimplify(v) for v in (a, b, c, y0, yp0))

    r = sp.Symbol("r")
    x = sp.Symbol("x", real=True)
    y = sp.Function("y")(x)

    char_poly = a * r**2 + b * r + c
    disc = b**2 - 4 * a * c
    roots = sp.solve(sp.Eq(char_poly, 0), r)

    if disc > 0:
        case = "Distinct real roots"
    elif disc == 0:
        case = "Repeated real roots"
    else:
        case = "Complex conjugate roots"

    ode = sp.Eq(a * sp.Derivative(y, x, 2) + b * sp.Derivative(y, x) + c * y, f_expr)
    general_sol = sp.dsolve(ode, y)

    try:
        particular_sol = sp.dsolve(
            ode,
            y,
            ics={y.subs(x, 0): y0, sp.Derivative(y, x).subs(x, 0): yp0},
        )
    except MATH_ERRORS:
        particular_sol = None

    return {
        "ode": ode,
        "char_poly": sp.Eq(char_poly, 0),
        "discriminant": disc,
        "roots": roots,
        "case": case,
        "general": general_sol,
        "particular": particular_sol,
    }


def part_b_menu():
    """Run the Part B menu."""
    print("\n--- Part B: Second-Order Constant-Coefficient ODE Solver ---")
    print("1. Preset 1 (Distinct real): y'' - 5y' + 6y = 0, y(0)=2, y'(0)=5")
    print("2. Preset 2 (Repeated real): y'' + 4y' + 4y = 0, y(0)=1, y'(0)=0")
    print("3. Preset 3 (Complex roots): y'' + 2y' + 5y = 0, y(0)=1, y'(0)=0")
    print("4. Custom ay'' + by' + cy = f(x)")
    choice = input("Select option (1-4): ").strip()

    x = sp.Symbol("x", real=True)
    if choice == "1":
        res = solve_second_order_cc(1, -5, 6, sp.Integer(0), 2, 5)
    elif choice == "2":
        res = solve_second_order_cc(1, 4, 4, sp.Integer(0), 1, 0)
    elif choice == "3":
        res = solve_second_order_cc(1, 2, 5, sp.Integer(0), 1, 0)
    elif choice == "4":
        a = prompt_float("a", allow_zero=False)
        b = prompt_float("b")
        c = prompt_float("c")
        f_expr = prompt_expr("f(x) (enter 0 for homogeneous)", {"x": x})
        y0 = prompt_float("y(0)")
        yp0 = prompt_float("y'(0)")
        res = solve_second_order_cc(a, b, c, f_expr, y0, yp0)
    else:
        print("Unsupported option for Part B.")
        return

    print(f"ODE: {res['ode']}")
    print(f"Characteristic equation: {res['char_poly']} (Discriminant = {res['discriminant']})")
    print(f"Roots: {res['roots']}")
    print(f"Case: {res['case']}")
    print(f"General solution: {res['general']}")
    if res["particular"] is not None:
        print(f"Particular solution: {res['particular']}")


# ==============================================================================
# PART C: Practical Dynamics Problem — Newton's Law of Cooling
# ==============================================================================
def euler_solver(f, t0: float, t_end: float, y0: float, h: float):
    """Solve y' = f(t, y) using Euler's method."""
    if h <= 0 or t_end <= t0:
        raise ValueError("Step size h must be positive and t_end > t0.")
    n = int(round((t_end - t0) / h))
    t = np.linspace(t0, t0 + n * h, n + 1)
    y = np.zeros(n + 1, dtype=float)
    y[0] = float(y0)
    for i in range(n):
        y[i + 1] = y[i] + h * f(t[i], y[i])
    return t, y


def rk4_solver(f, t0: float, t_end: float, y0: float, h: float):
    """Solve y' = f(t, y) using the fourth-order Runge-Kutta method."""
    if h <= 0 or t_end <= t0:
        raise ValueError("Step size h must be positive and t_end > t0.")
    n = int(round((t_end - t0) / h))
    t = np.linspace(t0, t0 + n * h, n + 1)
    y = np.zeros(n + 1, dtype=float)
    y[0] = float(y0)
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + 0.5 * h, y[i] + 0.5 * h * k1)
        k3 = f(t[i] + 0.5 * h, y[i] + 0.5 * h * k2)
        k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return t, y


def run_part_c_cooling(
    temp_start: float = 90.0,
    temp_ambient: float = 25.0,
    t_ref: float = 10.0,
    temp_ref: float = 60.0,
    t_end: float = 30.0,
    step_sizes=(5.0, 1.0),
    save_plot: bool = True,
):
    """Compare exact, Euler and RK4 solutions for Newton's Law of Cooling."""
    if temp_start == temp_ambient or temp_ref == temp_ambient or t_ref <= 0:
        raise ValueError("Invalid cooling parameters for fitting k.")

    k = (1.0 / t_ref) * np.log((temp_start - temp_ambient) / (temp_ref - temp_ambient))

    def rate(_t, temp):
        return -k * (temp - temp_ambient)

    def exact(t):
        return temp_ambient + (temp_start - temp_ambient) * np.exp(-k * t)

    exact_end = exact(t_end)
    print("\n--- Part C: Newton's Law of Cooling ---")
    print("ODE: dT/dt = -k(T - Ta)")
    print(f"Fitted k = {k:.6f} min^-1 | Analytical T({t_end:.0f}) = {exact_end:.4f} °C")
    print(f"{'Method':<10} {'h (min)':<10} {'T_end (°C)':<13} {'Max Error (°C)':<15}")
    print("-" * 50)

    t_fine = np.linspace(0.0, t_end, 300)
    plt.figure(figsize=(9, 5))
    plt.plot(t_fine, exact(t_fine), "k-", linewidth=2.2, label="Analytical (Exact)")

    rows = []
    solvers = (("Euler", euler_solver, "--o"), ("RK4", rk4_solver, ":s"))
    for h in step_sizes:
        for name, solver, style in solvers:
            t_num, y_num = solver(rate, 0.0, t_end, temp_start, h)
            error = float(np.max(np.abs(exact(t_num) - y_num)))
            rows.append((name, h, y_num[-1], error))
            print(f"{name:<10} {h:<10.2f} {y_num[-1]:<13.4f} {error:<15.6f}")
            plt.plot(t_num, y_num, style, markersize=4, label=f"{name} (h={h} min)")

    plt.title("Newton's Law of Cooling: Analytical vs. Custom Euler & RK4")
    plt.xlabel("Time, t (minutes)")
    plt.ylabel("Temperature, T (°C)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()

    if save_plot:
        out = ensure_output_dir() / "part_c_cooling.png"
        plt.savefig(out, dpi=150)
        print(f"Saved plot: {out}")
        plt.show()
    plt.close()

    print(
        f"Interpretation: After {t_end:.0f} minutes in a {temp_ambient:.0f} °C environment, "
        f"the sample cools exponentially to ~{exact_end:.2f} °C and continues "
        "approaching ambient temperature."
    )
    return k, exact_end, rows


# ==============================================================================
# PART D: Laplace Transform IVP
# ==============================================================================
def run_part_d_laplace(save_plot: bool = True):
    """Solve y'' + 3y' + 2y = 2 with zero initial values using Laplace transforms."""
    t = sp.Symbol("t", positive=True)
    s = sp.Symbol("s", positive=True)
    y_s = sp.Symbol("Y")

    # L{y''} + 3L{y'} + 2L{y} = L{2}, where y(0)=0 and y'(0)=0
    lhs_laplace = s**2 * y_s + 3 * s * y_s + 2 * y_s
    rhs_laplace = sp.laplace_transform(sp.Integer(2), t, s, noconds=True)
    y_s_sol = sp.solve(sp.Eq(lhs_laplace, rhs_laplace), y_s)[0]

    partial_frac = sp.apart(y_s_sol, s)
    y_t = sp.inverse_laplace_transform(partial_frac, s, t)

    print("\n--- Part D: Laplace Transform Solution ---")
    print("IVP: y'' + 3y' + 2y = 2, y(0) = 0, y'(0) = 0")
    print(f"Y(s) = {y_s_sol}")
    print(f"Partial fractions: {partial_frac}")
    print(f"y(t) = {sp.simplify(y_t)}")
    print("Long-term behaviour: As t -> infinity, exp(-t) and exp(-2t) -> 0, so y(t) -> 1.")

    y_func = sp.lambdify(t, y_t, "numpy")
    t_vals = np.linspace(0.0, 6.0, 300)

    plt.figure(figsize=(9, 5))
    plt.plot(t_vals, y_func(t_vals), "b-", linewidth=2.2, label="y(t) = 1 - 2e^(-t) + e^(-2t)")
    plt.axhline(1.0, color="r", linestyle="--", label="Steady-state y(t) = 1")
    plt.title("Laplace Solution of y'' + 3y' + 2y = 2")
    plt.xlabel("Time, t (seconds)")
    plt.ylabel("Response, y(t) (units)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()

    if save_plot:
        out = ensure_output_dir() / "part_d_laplace.png"
        plt.savefig(out, dpi=150)
        print(f"Saved plot: {out}")
        plt.show()
    plt.close()
    return y_t


# ==============================================================================
# PART E: Automated Verification Test Suite (>= 6 Cases)
# ==============================================================================
def run_test_table():
    """Run six test cases and print a PASS/FAIL table."""
    x = sp.Symbol("x", real=True)
    results = []

    # 1. Part A separable
    a1 = solve_first_order("Separable", -2 * x * sp.Function("y")(x), 0, 3, "Separation")
    diff = sp.simplify(a1["particular"] - 3 * sp.exp(-(x**2)))
    results.append(
        ("T1: Part A separable", "3*exp(-x^2)", str(a1["particular"]),
         diff == 0 and a1["residual"] == 0)
    )

    # 2 and 3. Part B root cases
    for name, b, c, y0, yp0, expected in (
        ("T2: Part B distinct roots", -5, 6, 2, 5, "Distinct real roots"),
        ("T3: Part B complex roots", 2, 5, 1, 0, "Complex conjugate roots"),
    ):
        case = solve_second_order_cc(1, b, c, sp.Integer(0), y0, yp0)["case"]
        results.append((name, expected, case, case == expected))

    # 4. Part C cooling T(30)
    _, temp_30, _ = run_part_c_cooling(save_plot=False)
    results.append(
        ("T4: Part C T(30) exact", "~35.1479 °C", f"{temp_30:.4f} °C",
         abs(temp_30 - 35.1479) < 0.01)
    )

    # 5. Part D Laplace steady state
    y_t = run_part_d_laplace(save_plot=False)
    y_inf = sp.limit(y_t, sp.Symbol("t", positive=True), sp.oo)
    results.append(("T5: Part D limit t->inf", "1", str(y_inf), y_inf == 1))

    # 6. Part E validation guard
    try:
        solve_second_order_cc(0, 1, 1, sp.Integer(0), 0, 0)
        guard_ok = False
    except ValueError:
        guard_ok = True
    actual = "ValueError raised" if guard_ok else "No error"
    results.append(("T6: Reject a=0 in Part B", "ValueError", actual, guard_ok))

    print("\n--- Part E: Verification Test Table ---")
    print(f"{'Case':<28} {'Expected':<24} {'Actual':<24} {'Status'}")
    print("-" * 86)
    for case, exp_val, act_val, passed in results:
        print(f"{case:<28} {exp_val:<24} {act_val:<24} {'PASS' if passed else 'FAIL'}")


# ==============================================================================
# MAIN MENU
# ==============================================================================
def main():
    """Show the main menu until the user exits."""
    actions = {
        "1": part_a_menu,
        "2": part_b_menu,
        "3": run_part_c_cooling,
        "4": run_part_d_laplace,
        "5": run_test_table,
    }
    while True:
        print("\n=== ODE Solver Toolkit (GSU 07312) ===")
        print("1. Part A: First-Order ODEs")
        print("2. Part B: Second-Order Constant-Coefficient ODEs")
        print("3. Part C: Newton's Law of Cooling (Analytical, Euler, RK4)")
        print("4. Part D: Laplace Transform IVP")
        print("5. Part E: Run Automated Test Table (6 cases)")
        print("6. Exit")

        choice = input("Enter choice (1-6): ").strip()
        if choice == "6":
            print("Exiting ODE Solver Toolkit.")
            break
        if choice not in actions:
            print("Unsupported menu option. Please enter a number from 1 to 6.")
            continue
        try:
            actions[choice]()
        except MATH_ERRORS as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()