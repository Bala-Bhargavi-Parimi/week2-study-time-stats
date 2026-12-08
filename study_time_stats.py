import numpy as np
import matplotlib.pyplot as plt


def summarize_array(values: np.ndarray) -> dict[str, float]:
    """Return central tendency, variance conventions, and standard deviations."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Input array must not be empty.")
    sample_var = float(arr.var(ddof=1)) if arr.size > 1 else float("nan")
    sample_std = float(np.sqrt(sample_var)) if arr.size > 1 else float("nan")
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "pop_var": float(arr.var(ddof=0)),
        "sample_var": sample_var,
        "pop_std": float(arr.std(ddof=0)),
        "sample_std": sample_std,
    }


def safe_pearson_correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute Pearson correlation safely, returning None when either vector is constant."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape or x_arr.size < 2:
        raise ValueError("Arrays must be non-empty (length >= 2) and have matching shapes.")
    if np.isclose(np.std(x_arr, ddof=0), 0.0) or np.isclose(np.std(y_arr, ddof=0), 0.0):
        return None
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def run_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    rate: float,
    steps: int = 20,
    w_init: float = 0.0,
) -> tuple[list[int], list[float], list[float]]:
    """Run gradient descent for MSE loss L(w) = mean((w*x - y)^2)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w = float(w_init)
    step_list: list[int] = []
    w_history: list[float] = []
    loss_history: list[float] = []

    for step in range(steps):
        residual = w * x_arr - y_arr
        loss = float(np.mean(residual ** 2))
        gradient = float(2.0 * np.mean(x_arr * residual))
        step_list.append(step)
        w_history.append(w)
        loss_history.append(loss)
        w = w - rate * gradient

    return step_list, w_history, loss_history


def plot_loss_comparison(
    histories: dict[float, tuple[list[int], list[float], list[float]]],
    output_path: str = "loss_comparison.png",
) -> None:
    """Save a line plot comparing MSE loss across learning rates."""
    plt.figure(figsize=(8, 5))
    for rate, (steps, _, losses) in histories.items():
        plt.plot(steps, losses, marker="o", markersize=4, label=f"lr = {rate}")
    plt.title("Gradient Descent MSE Loss by Learning Rate (8-Point Study Sample)")
    plt.xlabel("Iteration (Step)")
    plt.ylabel("Mean Squared Error Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    # 8 paired observations (teaching sample; non-causal)
    study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    quiz_marks = np.array([42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0], dtype=float)

    base_stats = summarize_array(study_hours)
    dot_prod = float(np.dot(study_hours[:4], quiz_marks[:4]))
    pop_cov = float(np.cov(study_hours, quiz_marks, ddof=0)[0, 1])
    sample_cov = float(np.cov(study_hours, quiz_marks, ddof=1)[0, 1])
    corr = safe_pearson_correlation(study_hours, quiz_marks)

    print("=== Base 8-Day Study Hours Summary ===")
    for k, v in base_stats.items():
        print(f"  {k}: {v:.4f}")
    print(f"  dot_product (first 4 pairs): {dot_prod:.4f}")
    print(f"  pop_covariance (ddof=0): {pop_cov:.4f}")
    print(f"  sample_covariance (ddof=1): {sample_cov:.4f}")
    print(f"  pearson_correlation: {corr:.4f}")

    # Outlier check: replace last study-hour value 5.0 -> 25.0
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    outlier_stats = summarize_array(outlier_hours)
    print("\n=== Outlier Study Hours Summary (5.0 -> 25.0) ===")
    for k, v in outlier_stats.items():
        print(f"  {k}: {v:.4f}")

    # Constant vector boundary check
    constant_hours = np.full(8, 5.0, dtype=float)
    const_corr = safe_pearson_correlation(constant_hours, quiz_marks)
    print("\n=== Constant Vector Correlation Guard ===")
    print(f"  constant_hours std (ddof=0): {np.std(constant_hours, ddof=0):.4f}")
    print(f"  pearson_correlation with constant vector: {const_corr} (undefined due to zero std)")

    # Gradient descent across learning rates 0.01 and 0.1 (plus 0.3 for step-size comparison)
    x_gd = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    y_gd = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0], dtype=float)
    rates = [0.01, 0.1, 0.3]
    histories: dict[float, tuple[list[int], list[float], list[float]]] = {}

    print("\n=== Gradient Descent Comparison (Start w = 0.0, 20 steps) ===")
    for r in rates:
        steps_list, w_hist, loss_hist = run_gradient_descent(x_gd, y_gd, rate=r, steps=20, w_init=0.0)
        histories[r] = (steps_list, w_hist, loss_hist)
        print(
            f"  rate={r}: initial_loss={loss_hist[0]:.4f} -> final_loss={loss_hist[-1]:.4f}, "
            f"final_w={w_hist[-1]:.4f}"
        )

    plot_loss_comparison(histories, output_path="loss_comparison.png")
    print("\nSaved loss comparison chart to loss_comparison.png")


if __name__ == "__main__":
    main()