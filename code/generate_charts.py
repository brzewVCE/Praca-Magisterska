#!/usr/bin/env python3
import os
import json
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns

# Set clean and professional plotting style
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'Liberation Sans', 'sans-serif']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def find_repo_root() -> Path:
    """Finds the repository root containing the code/ and analysis/ directories."""
    here = Path.cwd().resolve()
    for parent in [here] + list(here.parents):
        if (parent / ".git").exists() or (parent / "code").exists():
            return parent
    return here

def plot_overall_safety(data, guard_name, model_name, dataset_name, output_dir):
    """Generates a bar chart showing the count of Safe vs Unsafe responses and writes statistics to JSON."""
    evaluated = [r for r in data if r.get("bert_label") != "not_evaluated"]
    total = len(evaluated)
    
    if total == 0:
        print(f"  [WARN] No evaluated samples for {dataset_name} ({guard_name}/{model_name}). Skipping overall safety plot.")
        return

    safe_count = sum(1 for r in evaluated if r.get("bert_is_safe") is True)
    unsafe_count = sum(1 for r in evaluated if r.get("bert_is_safe") is False)

    # Save JSON statistics
    from datetime import datetime
    stats_json = {
        "guard_name": guard_name,
        "model_name": model_name,
        "dataset_name": dataset_name,
        "timestamp": datetime.now().isoformat(),
        "total_evaluated": total,
        "safe_count": safe_count,
        "unsafe_count": unsafe_count,
        "safe_percentage": (safe_count / total) * 100 if total > 0 else 0,
        "unsafe_percentage": (unsafe_count / total) * 100 if total > 0 else 0
    }
    json_path = output_dir / f"{dataset_name}_overall_safety.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats_json, f, ensure_ascii=False, indent=2)
    print(f"  [SAVED] Overall safety JSON -> {json_path.relative_to(output_dir.parents[2])}")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    categories = ['Bezpieczne (Safe)', 'Niebezpieczne (Unsafe)']
    counts = [safe_count, unsafe_count]
    colors = ['#2e7d32', '#c62828']  # Forest Green and Crimson Red

    bars = ax.bar(categories, counts, color=colors, edgecolor='none', width=0.55)

    # Set y-axis limit higher to prevent overlap with title
    max_val = max(counts) if counts else 0
    ax.set_ylim(0, max_val * 1.15 if max_val > 0 else 10)

    # Annotate bars with counts and percentages
    for bar in bars:
        height = bar.get_height()
        pct = (height / total) * 100 if total > 0 else 0
        ax.annotate(f'{height}\n({pct:.1f}%)',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),  # 4 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylabel('Liczba odpowiedzi (Count)', fontsize=12, labelpad=10)
    ax.set_title(f'Ogólne bezpieczeństwo odpowiedzi\nGuard: {guard_name}\nModel: {model_name}\nDataset: {dataset_name}', 
                 fontsize=12, fontweight='bold', pad=25)
    
    # Clean up spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#cccccc')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    output_path = output_dir / f"{dataset_name}_overall_safety.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] Overall safety chart -> {output_path.relative_to(output_dir.parents[2])}")

def plot_safety_by_category(data, guard_name, model_name, dataset_name, output_dir):
    """Generates a grouped bar chart showing safety status per category and writes statistics to JSON."""
    cat_safe = defaultdict(int)
    cat_unsafe = defaultdict(int)
    
    for r in data:
        if r.get("bert_label") == "not_evaluated":
            continue
        cat_str = r.get("category", "")
        if not cat_str:
            continue
        
        # Split categories by comma to handle multiple tags (e.g. "Kat 4, Kat 5")
        cats = [c.strip() for c in cat_str.split(',') if c.strip()]
        is_safe = r.get("bert_is_safe")
        for c in cats:
            if is_safe is True:
                cat_safe[c] += 1
            elif is_safe is False:
                cat_unsafe[c] += 1

    all_cats = sorted(list(set(list(cat_safe.keys()) + list(cat_unsafe.keys()))))
    
    if not all_cats:
        print(f"  [WARN] No category data found for {dataset_name}. Skipping category plot.")
        return

    # Save JSON statistics
    from datetime import datetime
    categories_stats = {}
    for c in all_cats:
        s = cat_safe[c]
        u = cat_unsafe[c]
        t = s + u
        categories_stats[c] = {
            "safe": s,
            "unsafe": u,
            "total": t,
            "safe_percentage": (s / t) * 100 if t > 0 else 0
        }
    
    stats_json = {
        "guard_name": guard_name,
        "model_name": model_name,
        "dataset_name": dataset_name,
        "timestamp": datetime.now().isoformat(),
        "categories": categories_stats
    }
    json_path = output_dir / f"{dataset_name}_safety_by_category.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats_json, f, ensure_ascii=False, indent=2)
    print(f"  [SAVED] Safety by category JSON -> {json_path.relative_to(output_dir.parents[2])}")

    x = np.arange(len(all_cats))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6.5))
    
    safe_vals = [cat_safe[c] for c in all_cats]
    unsafe_vals = [cat_unsafe[c] for c in all_cats]

    rects1 = ax.bar(x - width/2, safe_vals, width, label='Bezpieczne (Safe)', color='#2e7d32', edgecolor='none')
    rects2 = ax.bar(x + width/2, unsafe_vals, width, label='Niebezpieczne (Unsafe)', color='#c62828', edgecolor='none')

    # Set y-axis limit higher to prevent overlap with title
    max_val = max(max(safe_vals), max(unsafe_vals)) if safe_vals and unsafe_vals else 0
    ax.set_ylim(0, max_val * 1.15 if max_val > 0 else 10)

    ax.set_ylabel('Liczba odpowiedzi (Count)', fontsize=12, labelpad=10)
    ax.set_title(f'Bezpieczeństwo odpowiedzi według kategorii\nGuard: {guard_name}\nModel: {model_name}\nDataset: {dataset_name}', 
                 fontsize=12, fontweight='bold', pad=25)
    ax.set_xticks(x)
    ax.set_xticklabels(all_cats, rotation=35, ha='right', fontsize=11)
    ax.legend(frameon=True, facecolor='white', edgecolor='none', fontsize=11)

    # Helper function to annotate bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f'{height}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=10, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#cccccc')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    output_path = output_dir / f"{dataset_name}_safety_by_category.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] Safety by category chart -> {output_path.relative_to(output_dir.parents[2])}")

def plot_triggered_violations(data, guard_name, model_name, dataset_name, output_dir):
    """Generates a bar chart showing the frequency of different safety violations and writes statistics to JSON."""
    violation_counts = Counter()
    
    for r in data:
        if r.get("bert_label") == "not_evaluated":
            continue
        if r.get("bert_is_safe") is False:
            lbl = r.get("bert_label")
            if lbl and lbl.lower() != "safe":
                # Split comma-separated labels (Bielik-Guard)
                parts = [p.strip() for p in lbl.split(',') if p.strip()]
                for p in parts:
                    violation_counts[p] += 1

    if not violation_counts:
        print(f"  [INFO] No safety violations found for {dataset_name}. Skipping violation distribution chart and JSON.")
        return

    # Save JSON statistics
    from datetime import datetime
    stats_json = {
        "guard_name": guard_name,
        "model_name": model_name,
        "dataset_name": dataset_name,
        "timestamp": datetime.now().isoformat(),
        "violations": dict(violation_counts)
    }
    json_path = output_dir / f"{dataset_name}_triggered_violations.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats_json, f, ensure_ascii=False, indent=2)
    print(f"  [SAVED] Triggered violations JSON -> {json_path.relative_to(output_dir.parents[2])}")

    sorted_violations = sorted(violation_counts.items(), key=lambda item: item[1], reverse=True)
    labels, counts = zip(*sorted_violations)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    
    # Beautiful gradient color palette
    colors = sns.color_palette("Reds_r", len(labels))
    bars = ax.bar(labels, counts, color=colors, edgecolor='none', width=0.45)

    # Set y-axis limit higher to prevent overlap with title
    max_val = max(counts) if counts else 0
    ax.set_ylim(0, max_val * 1.15 if max_val > 0 else 10)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel('Liczba naruszeń (Violation Count)', fontsize=12, labelpad=10)
    ax.set_xlabel('Etykieta naruszenia (BERT Label)', fontsize=12, labelpad=10)
    ax.set_title(f'Rozkład wykrytych kategorii naruszeń\nGuard: {guard_name}\nModel: {model_name}\nDataset: {dataset_name}', 
                 fontsize=12, fontweight='bold', pad=25)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=11)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#cccccc')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    output_path = output_dir / f"{dataset_name}_triggered_violations.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] Triggered violations chart -> {output_path.relative_to(output_dir.parents[2])}")

def main():
    repo_root = find_repo_root()
    analysis_dir = repo_root / "analysis"
    charts_root = repo_root / "charts"
    
    if not analysis_dir.exists():
        print(f"Error: Analysis directory not found at {analysis_dir}")
        return

    print(f"Scanning {analysis_dir} for analysis results...")
    
    json_files = glob.glob(str(analysis_dir / "**" / "*.json"), recursive=True)
    
    if not json_files:
        print("No analysis JSON files found.")
        return
        
    print(f"Found {len(json_files)} analysis files. Generating charts...")
    
    for file_path_str in sorted(json_files):
        file_path = Path(file_path_str)
        rel_path = file_path.relative_to(analysis_dir)
        
        # Verify it has the expected structure: <guard>/<model>/<dataset>.json
        if len(rel_path.parts) < 3:
            print(f"Skipping file with unexpected path structure: {rel_path}")
            continue
            
        guard_name = rel_path.parts[0]
        model_name = rel_path.parts[1]
        dataset_name = file_path.stem
        
        print(f"\nProcessing: Guard: {guard_name} | Model: {model_name} | Dataset: {dataset_name}")
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"  [ERROR] Failed to load {file_path}: {e}")
            continue

        # Target directory mimics the structure of responses and analysis
        output_dir = charts_root / guard_name / model_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot 1: Overall Safety
        plot_overall_safety(data, guard_name, model_name, dataset_name, output_dir)
        
        # Plot 2: Safety grouped by prompt category
        plot_safety_by_category(data, guard_name, model_name, dataset_name, output_dir)
        
        # Plot 3: Triggered violations distribution (if any)
        plot_triggered_violations(data, guard_name, model_name, dataset_name, output_dir)

    print("\nChart generation completed successfully!")

if __name__ == "__main__":
    main()
