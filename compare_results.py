"""
Generate a comparison table from all evaluation results
"""
import csv
from pathlib import Path
import argparse


def load_metrics(csv_path):
    """Load metrics from a CSV file"""
    metrics = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            metrics[row['Metric']] = float(row['Value'])
    return metrics


def generate_comparison_table(output_dir, save_path=None):
    """Generate comparison table from all results"""
    
    output_dir = Path(output_dir)
    
    # Find all metric CSV files
    metric_files = list(output_dir.glob("*/results/metrics_*.csv"))
    
    if len(metric_files) == 0:
        print(f"No metric files found in {output_dir}")
        return
    
    print(f"Found {len(metric_files)} result files")
    
    # Load all metrics
    all_results = []
    for csv_path in sorted(metric_files):
        try:
            metrics = load_metrics(csv_path)
            
            # Extract method and k from path
            parts = csv_path.stem.split('_')
            method = parts[1] if len(parts) > 1 else "unknown"
            k = parts[2] if len(parts) > 2 else "N/A"
            
            all_results.append({
                'method': method,
                'k': k,
                'metrics': metrics,
                'path': csv_path
            })
        except Exception as e:
            print(f"Error loading {csv_path}: {e}")
    
    if len(all_results) == 0:
        print("No valid results found")
        return
    
    # Create comparison table
    print("\n" + "=" * 100)
    print("RETRIEVAL SYSTEM COMPARISON")
    print("=" * 100)
    print()
    
    # Header
    header = f"{'Method':<12} {'K':<8} {'mAP':<8} {'P@1':<8} {'P@5':<8} {'P@10':<8} {'Extr(ms)':<10} {'Query(ms)':<10}"
    print(header)
    print("-" * 100)
    
    # Rows
    table_lines = [header, "-" * 100]
    
    for result in sorted(all_results, key=lambda x: (x['method'], x['k'])):
        method = result['method']
        k = result['k']
        m = result['metrics']
        
        line = (
            f"{method:<12} {k:<8} "
            f"{m.get('mAP', 0):<8.4f} "
            f"{m.get('P@1', 0):<8.4f} "
            f"{m.get('P@5', 0):<8.4f} "
            f"{m.get('P@10', 0):<8.4f} "
            f"{m.get('avg_extraction_time', 0)*1000:<10.2f} "
            f"{m.get('avg_query_time', 0)*1000:<10.2f}"
        )
        print(line)
        table_lines.append(line)
    
    print("=" * 100)
    
    # Find best method
    best_map = max(all_results, key=lambda x: x['metrics'].get('mAP', 0))
    print(f"\nBest mAP: {best_map['method']} (K={best_map['k']}) - {best_map['metrics']['mAP']:.4f}")
    
    # Save to file if requested
    if save_path:
        save_path = Path(save_path)
        
        # Save as text
        with open(save_path, 'w') as f:
            f.write("RETRIEVAL SYSTEM COMPARISON\n")
            f.write("=" * 100 + "\n\n")
            for line in table_lines:
                f.write(line + "\n")
            f.write("=" * 100 + "\n")
            f.write(f"\nBest mAP: {best_map['method']} (K={best_map['k']}) - {best_map['metrics']['mAP']:.4f}\n")
        
        print(f"\nComparison saved to {save_path}")
        
        # Also save as CSV
        csv_path = save_path.with_suffix('.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Method', 'K', 'mAP', 'P@1', 'P@5', 'P@10', 'Extraction_Time_ms', 'Query_Time_ms'])
            
            for result in sorted(all_results, key=lambda x: (x['method'], x['k'])):
                m = result['metrics']
                writer.writerow([
                    result['method'],
                    result['k'],
                    f"{m.get('mAP', 0):.6f}",
                    f"{m.get('P@1', 0):.6f}",
                    f"{m.get('P@5', 0):.6f}",
                    f"{m.get('P@10', 0):.6f}",
                    f"{m.get('avg_extraction_time', 0)*1000:.4f}",
                    f"{m.get('avg_query_time', 0)*1000:.4f}"
                ])
        
        print(f"CSV saved to {csv_path}")
        
        # Save as Markdown
        md_path = save_path.with_suffix('.md')
        with open(md_path, 'w') as f:
            f.write("# Retrieval System Comparison\n\n")
            f.write("| Method | K | mAP | P@1 | P@5 | P@10 | Extraction (ms) | Query (ms) |\n")
            f.write("|--------|---|-----|-----|-----|------|----------------|------------|\n")
            
            for result in sorted(all_results, key=lambda x: (x['method'], x['k'])):
                m = result['metrics']
                f.write(
                    f"| {result['method']} | {result['k']} | "
                    f"{m.get('mAP', 0):.4f} | "
                    f"{m.get('P@1', 0):.4f} | "
                    f"{m.get('P@5', 0):.4f} | "
                    f"{m.get('P@10', 0):.4f} | "
                    f"{m.get('avg_extraction_time', 0)*1000:.2f} | "
                    f"{m.get('avg_query_time', 0)*1000:.2f} |\n"
                )
            
            f.write(f"\n**Best Method:** {best_map['method']} (K={best_map['k']}) - mAP: {best_map['metrics']['mAP']:.4f}\n")
        
        print(f"Markdown saved to {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate comparison table from results")
    parser.add_argument('--output_dir', type=str, default='output',
                       help='Directory containing result subdirectories')
    parser.add_argument('--save', type=str, default='comparison.txt',
                       help='Save comparison to file')
    
    args = parser.parse_args()
    
    generate_comparison_table(args.output_dir, args.save)


if __name__ == '__main__':
    main()
