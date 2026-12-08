import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_data(n=300, k=3, seed=42):
    """Generate clustered 2D data as a pandas DataFrame."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-10, 10, size=(k, 2))
    rows = [rng.normal(loc=c, scale=1.2, size=(n // k, 2)) for c in centers]
    X = np.vstack(rows)
    return pd.DataFrame(X, columns=["x", "y"])

def kmeans(df, k, max_iters=100, tol=1e-4, seed=0):
    """K-means on a pandas DataFrame with x, y columns."""
    X = df[["x", "y"]].to_numpy()
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), k, replace=False)].copy()

    labels = np.zeros(len(X), dtype=int)
    for it in range(max_iters):
        # Vectorized distance: (n, k)
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)

        # Update centroids
        new_centroids = np.array([
            X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
            for j in range(k)
        ])

        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            print(f"Converged at iteration {it}")
            break

    return labels, centroids

def plot_result(df, labels, centroids):
    """Plot clusters and centroids with matplotlib."""
    df = df.copy()
    df["cluster"] = labels

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: colored scatter of clusters + centroids
    colors = plt.cm.tab10(np.linspace(0, 1, len(centroids)))
    for j in range(len(centroids)):
        sub = df[df["cluster"] == j]
        axes[0].scatter(sub["x"], sub["y"], s=25, alpha=0.7,
                        color=colors[j], label=f"Cluster {j} (n={len(sub)})")
    axes[0].scatter(centroids[:, 0], centroids[:, 1],
                    marker="X", s=220, c="red", edgecolors="black",
                    linewidths=1.5, label="Centroids", zorder=5)
    axes[0].set_title("K-Means Clusters")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)

    # Right: cluster sizes as a pandas bar plot
    df["cluster"].value_counts().sort_index().plot(
        kind="bar", ax=axes[1], color=colors[:len(centroids)], edgecolor="black")
    axes[1].set_title("Points per Cluster")
    axes[1].set_xlabel("Cluster"); axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("kmeans_output.png", dpi=120)
    plt.show()
    print("Saved -> kmeans_output.png")

    # Also print pandas summary
    print("\nCluster means:")
    print(df.groupby("cluster")[["x", "y"]].mean().round(3))

if __name__ == "__main__":
    df = generate_data(n=300, k=3)
    labels, centroids = kmeans(df, k=3)
    plot_result(df, labels, centroids)