import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import timm

from pathlib import Path
from src.config import Config

CIFAR100_LABELS = {
    0: "apple", 1: "aquarium_fish", 2: "baby", 3: "bear", 4: "beaver",
    5: "bed", 6: "bee", 7: "beetle", 8: "bicycle", 9: "bottle",
    10: "bowl", 11: "boy", 12: "bridge", 13: "bus", 14: "butterfly",
    15: "camel", 16: "can", 17: "castle", 18: "caterpillar", 19: "cattle",
    20: "chair", 21: "chimpanzee", 22: "clock", 23: "cloud", 24: "cockroach",
    25: "couch", 26: "crab", 27: "crocodile", 28: "cup", 29: "dinosaur",
    30: "dolphin", 31: "elephant", 32: "flatfish", 33: "forest", 34: "fox",
    35: "girl", 36: "hamster", 37: "house", 38: "kangaroo", 39: "keyboard",
    40: "lamp", 41: "lawn_mower", 42: "leopard", 43: "lion", 44: "lizard",
    45: "lobster", 46: "man", 47: "maple_tree", 48: "motorcycle", 49: "mountain",
    50: "mouse", 51: "mushroom", 52: "oak_tree", 53: "orange", 54: "orchid",
    55: "otter", 56: "palm_tree", 57: "pear", 58: "pickup_truck", 59: "pine_tree",
    60: "plain", 61: "plate", 62: "poppy", 63: "porcupine", 64: "possum",
    65: "rabbit", 66: "raccoon", 67: "ray", 68: "road", 69: "rocket",
    70: "rose", 71: "sea", 72: "seal", 73: "shark", 74: "shrew",
    75: "skunk", 76: "skyscraper", 77: "snail", 78: "snake", 79: "spider",
    80: "squirrel", 81: "streetcar", 82: "sunflower", 83: "sweet_pepper",
    84: "table", 85: "tank", 86: "telephone", 87: "television", 88: "tiger",
    89: "tractor", 90: "train", 91: "trout", 92: "tulip", 93: "turtle",
    94: "wardrobe", 95: "whale", 96: "willow_tree", 97: "wolf", 98: "woman",
    99: "worm",
}


def read_csv_if_exists(path):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def clean_frame(df):
    df = df.copy()
    for col in ["idx", "mean", "stdev", "accuracy", "correct", "total"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def add_class_labels(df):
    df = df.copy()
    labels = {**CIFAR100_LABELS, Config().ood_label: "junk"}
    df["class_idx"] = pd.to_numeric(df["class"], errors="coerce").astype("Int64")
    df["class_label"] = df["class_idx"].map(labels).fillna(df["class"].astype(str))
    return df


# the columns that say which results folder a row came from
RESULTS_KEYS = ["model", "pretrain", "run", "results"]


def _read_results_files(results_dir, pattern):
    frames = []

    for csv_path in sorted(Path(results_dir).rglob(pattern)):
        df = pd.read_csv(csv_path)

        # <runs-dir>/<model>/<pretrain run>/<run>/results/<results name>/<file>.csv
        results = csv_path.parent
        run = results.parent.parent
        df["results"] = results.name
        measure_file = results / "measure.json"
        if measure_file.exists():
            for name, value in json.loads(measure_file.read_text())["settings"].items():
                df[name] = value
        df["run"] = run.name
        df["pretrain"] = run.parent.name
        df["model"] = run.parent.parent.name

        frames.append(df)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def collate_results(results_dir):
    """Every per-class and per-image results file under results_dir, as two tables."""
    per_class = _read_results_files(results_dir, "per_class_epoch_*.csv")
    per_image = _read_results_files(results_dir, "per_image_epoch_*.csv")

    if per_class.empty:
        raise RuntimeError(f"No per_class_epoch_*.csv files found in {results_dir}")

    return per_class, per_image


def overall_by_epoch(per_image):
    """Mean and stdev of explanation size, and accuracy, over all images per checkpoint."""
    return (
        per_image.groupby("idx", as_index=False)
        .agg(
            mean=("size", "mean"),
            stdev=("size", "std"),
            accuracy=("correct", "mean"),
            total=("size", "size"),
        )
        .sort_values("idx")
    )


def save_scatter_fit(df, x, y, out_path, title):
    plot_df = df[[x, y]].dropna().copy()
    plot_df[y] = pd.to_numeric(plot_df[y], errors="coerce")
    plot_df["_x_num"] = pd.to_numeric(plot_df[x], errors="coerce")
    plot_df = plot_df.dropna(subset=[y])

    if plot_df.empty:
        print(f"Skipping {out_path}: no data")
        return

    if plot_df["_x_num"].isna().any():
        plot_df["_x_num"] = range(len(plot_df))

    plt.figure()
    plt.scatter(plot_df["_x_num"], plot_df[y])

    if len(plot_df) > 1:
        coeffs = np.polyfit(plot_df["_x_num"], plot_df[y], deg=1)
        fit = np.poly1d(coeffs)
        xs = plot_df["_x_num"].sort_values()
        plt.plot(xs, fit(xs))

    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(title)
    plt.xticks(plot_df["_x_num"], plot_df[x].astype(str), rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def aggregate_per_class(df, idx_value=None):
    df = df[df["class"].astype(str) != "overall"].copy()
    df = add_class_labels(df)

    df["idx"] = pd.to_numeric(df["idx"], errors="coerce")
    df["mean"] = pd.to_numeric(df["mean"], errors="coerce")
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df["total"] = pd.to_numeric(df["total"], errors="coerce")

    df = df.dropna(subset=["idx", "mean", "correct", "total", "class_label"])
    df = df[df["total"] > 0]

    if idx_value is not None:
        df = df[df["idx"] == float(idx_value)]

    if df.empty:
        return pd.DataFrame()

    df["weighted_mean"] = df["mean"] * df["total"]

    grouped = (
        df.groupby(["class_idx", "class_label"], as_index=False)
        .agg(
            weighted_mean=("weighted_mean", "sum"),
            correct=("correct", "sum"),
            total=("total", "sum"),
        )
    )

    grouped["exp_mean"] = grouped["weighted_mean"] / grouped["total"]
    grouped["accuracy"] = grouped["correct"] / grouped["total"]

    return grouped


def save_per_class_bar(df, out_path):
    grouped = aggregate_per_class(df)

    if grouped.empty:
        print(f"Skipping {out_path}: no per-class data")
        return

    grouped = grouped.sort_values("exp_mean", ascending=False)

    plt.figure(figsize=(max(10, len(grouped) * 0.3), 6))
    plt.bar(grouped["class_label"], grouped["exp_mean"])
    plt.xlabel("class")
    plt.ylabel("mean explanation size")
    plt.title("Explanation size per class")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_top_bottom_class_lines(df, out_path):
    df = df[df["class"].astype(str) != "overall"].copy()
    df = add_class_labels(df)

    df["idx"] = pd.to_numeric(df["idx"], errors="coerce")
    df["mean"] = pd.to_numeric(df["mean"], errors="coerce")
    df["total"] = pd.to_numeric(df["total"], errors="coerce")

    df = df.dropna(subset=["idx", "mean", "total", "class_label"])
    df = df[df["total"] > 0]

    if df.empty:
        print(f"Skipping {out_path}: no data")
        return

    df["weighted_mean"] = df["mean"] * df["total"]

    by_class = (
        df.groupby("class_label", as_index=False)
        .agg(
            weighted_mean=("weighted_mean", "sum"),
            total=("total", "sum"),
        )
    )
    by_class["overall_exp_mean"] = by_class["weighted_mean"] / by_class["total"]
    by_class = by_class.sort_values("overall_exp_mean", ascending=False)

    selected = pd.concat([by_class.head(2), by_class.tail(2)])["class_label"].drop_duplicates().tolist()

    plot_df = (
        df[df["class_label"].isin(selected)]
        .groupby(["idx", "class_label"], as_index=False)
        .agg(
            weighted_mean=("weighted_mean", "sum"),
            total=("total", "sum"),
        )
    )
    plot_df["exp_mean"] = plot_df["weighted_mean"] / plot_df["total"]
    plot_df = plot_df.sort_values("idx")

    plt.figure()

    for label in selected:
        rows = plot_df[plot_df["class_label"] == label]
        plt.plot(rows["idx"], rows["exp_mean"], marker="o", label=label)

    plt.xlabel("idx")
    plt.ylabel("exp_mean")
    plt.title("Top/bottom class explanation size by idx")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_per_class_bar_by_selected_idx(df, out_path, selected_idxs=None):
    df = df[df["class"].astype(str) != "overall"].copy()
    df["idx"] = pd.to_numeric(df["idx"], errors="coerce")

    available_idxs = sorted(int(i) for i in df["idx"].dropna().unique())

    if not available_idxs:
        print(f"Skipping {out_path}: no idx values")
        return

    if selected_idxs is None:
        # the first and last fine-tuned checkpoints (0 is the pretrained model)
        fine_tuned = [i for i in available_idxs if i > 0] or available_idxs
        selected_idxs = tuple(dict.fromkeys((fine_tuned[0], fine_tuned[-1])))
    last_idx = available_idxs[-1]

    print("Available per-class idx:", available_idxs)
    print("Plotting per-class idx:", selected_idxs)

    fig, axes = plt.subplots(
        nrows=len(selected_idxs) * 2,
        ncols=1,
        figsize=(28, 8 * len(selected_idxs)),
        sharex=False,
    )

    if len(selected_idxs) * 2 == 1:
        axes = [axes]

    for row_i, idx_value in enumerate(selected_idxs):
        exp_ax = axes[row_i * 2]
        acc_ax = axes[row_i * 2 + 1]

        grouped = aggregate_per_class(df, idx_value)

        if grouped.empty:
            exp_ax.set_title(f"idx {idx_value}: no data")
            exp_ax.axis("off")
            acc_ax.axis("off")
            continue

        grouped = grouped.sort_values("exp_mean", ascending=False)
        bar_color = "green" if int(idx_value) == last_idx else None  # the final checkpoint

        exp_ax.bar(grouped["class_label"], grouped["exp_mean"], color=bar_color)
        exp_ax.set_title(f"Explanation size per class — idx {idx_value}")
        exp_ax.set_xlabel("class")
        exp_ax.set_ylabel("mean explanation size")
        exp_ax.tick_params(axis="x", rotation=90)

        acc_ax.bar(grouped["class_label"], grouped["accuracy"], color=bar_color)
        acc_ax.set_title(f"Accuracy per class — idx {idx_value}")
        acc_ax.set_xlabel("class")
        acc_ax.set_ylabel("accuracy")
        acc_ax.set_ylim(0, 1)
        acc_ax.tick_params(axis="x", rotation=90)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def visualize(results_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    per_class, per_image = collate_results(results_dir)

    # every row of every results folder, with the folder's keys and measure settings
    per_class.to_csv(os.path.join(out_dir, "collated_per_class.csv"), index=False)
    per_image.to_csv(os.path.join(out_dir, "collated_per_image.csv"), index=False)

    # one set of plots per results folder: runs with different settings aren't pooled
    for keys, class_rows in per_class.groupby(RESULTS_KEYS):
        folder_out = os.path.join(out_dir, *keys)
        os.makedirs(folder_out, exist_ok=True)

        image_rows = (
            per_image[(per_image[RESULTS_KEYS] == pd.Series(keys, index=RESULTS_KEYS)).all(axis=1)]
            if not per_image.empty else per_image
        )

        print(f"Plotting {'/'.join(keys)} -> {folder_out}")
        visualize_results_folder(class_rows, image_rows, folder_out)


def visualize_results_folder(per_class, per_image, out_dir):
    if per_image.empty:
        # results measured before per-image files existed
        print("  no per_image files: skipping the overall-by-checkpoint plots")
    else:
        overall = overall_by_epoch(per_image)
        overall.to_csv(os.path.join(out_dir, "overall_by_checkpoint.csv"), index=False)
        _overall_plots(overall, out_dir)

    _per_class_plots(per_class, out_dir)


def _overall_plots(overall, out_dir):
    save_scatter_fit(
        overall,
        x="idx",
        y="stdev",
        out_path=os.path.join(out_dir, "stdev_by_idx.png"),
        title="Stdev by idx",
    )

    save_scatter_fit(
        overall,
        x="idx",
        y="accuracy",
        out_path=os.path.join(out_dir, "accuracy_by_idx.png"),
        title="Accuracy by idx",
    )

    save_scatter_fit(
        overall,
        x="idx",
        y="mean",
        out_path=os.path.join(out_dir, "mean_by_idx.png"),
        title="Mean explanation size by idx",
    )


def _per_class_plots(per_class, out_dir):
    save_per_class_bar(
        per_class,
        out_path=os.path.join(out_dir, "per_class_explanation_size.png"),
    )

    save_top_bottom_class_lines(
        per_class,
        out_path=os.path.join(out_dir, "top_bottom_classes_by_idx.png"),
    )

    save_per_class_bar_by_selected_idx(
        per_class,
        # the first and last fine-tuned checkpoints
        out_path=os.path.join(out_dir, "per_class_explanation_size_first_last.png"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="runs")
    parser.add_argument("--out-dir", default="visualizations")
    args = parser.parse_args()
    cfg = Config()

    # UNUSED: builds the model and never uses it (only slows startup)
    model = timm.create_model(cfg.model, pretrained=False, num_classes=cfg.num_classes)

    visualize(args.results_dir, args.out_dir)
