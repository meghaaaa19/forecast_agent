import matplotlib.pyplot as plt
from diagnostics.decomposition import decompose_series
from diagnostics.outliers import detect_outliers_residual


def plot_time_series(series_df, column):
    plt.figure(figsize=(10, 4))
    plt.plot(series_df["Period"], series_df[column], label="Actual")
    plt.title(f"{column} Time Series")
    plt.xlabel("Period")
    plt.ylabel(column)
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_decomposition(series_df, column, freq):
    decomposition = decompose_series(series_df, column, freq)

    if decomposition is None:
        print("Series too short for decomposition.")
        return

    decomposition.plot()
    plt.tight_layout()
    plt.show()


def plot_outliers(series_df, column, freq):
    report = detect_outliers_residual(series_df, column, freq)

    plt.figure(figsize=(10, 4))
    plt.plot(series_df["Period"], series_df[column], label="Actual")

    if report["outlier_count"] > 0:
        dates = [d["date"] for d in report["outlier_details"]]
        values = [d["actual_value"] for d in report["outlier_details"]]

        plt.scatter(dates, values, color="red", label="Outliers", zorder=5)

    plt.title(f"{column} with Outliers")
    plt.xlabel("Period")
    plt.ylabel(column)
    plt.grid(True)
    plt.legend()
    plt.show()