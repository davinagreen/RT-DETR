import time
import sys
from pathlib import Path
from train_faster_rcnn import train
from evaluate_faster_rcnn import evaluate


def run_visualization():
    """Run visualization script"""
    try:
        print('\nStep 3: Generate prediction visualization')
        print('-'*60)
        import visualize_faster_rcnn
        print('Generating detection result visualization...')
        visualize_faster_rcnn.visualize_split(split='test', max_images=100, score_thresh=0.5)
        print('✓ Prediction visualization completed, results saved in predictions/test/')
        return True
    except Exception as e:
        print(f'⚠ Visualization generation failed: {e}')
        return False


def run_metrics_visualization():
    """Run metrics visualization script"""
    try:
        print('\nStep 4: Generate metrics visualization')
        print('-'*60)
        import metrics_visualization
        print('Generating performance metrics charts...')
        metrics_visualization.main()
        print('✓ Metrics visualization completed, results saved in metrics_plots/')
        return True
    except Exception as e:
        print(f'⚠ Metrics visualization generation failed: {e}')
        return False


def main():
    """Main function"""
    print('='*60)
    print('Faster R-CNN Insect Detection System - Complete process')
    print('='*60)
    
    total_start_time = time.time()
    
    # Step 1: Train model
    print('\nStep 1: Train model')
    print('-'*60)
    train_start_time = time.time()
    try:
        model, train_time = train()
        total_train_time = time.time() - train_start_time
        print(f'\n✓ Training completed!')
        print(f'Training time: {train_time:.2f} seconds ({train_time/60:.2f} minutes)')
        train_success = True
    except Exception as e:
        print(f'\n✗ Training failed: {e}')
        train_success = False
        train_time = 0
    
    # Step 2: Evaluate model
    if train_success:
        print('\nStep 2: Evaluate model')
        print('-'*60)
        eval_start_time = time.time()
        try:
            results = evaluate()
            eval_time = time.time() - eval_start_time
            print(f'\n✓ Evaluation completed!')
            print(f'Evaluation time: {eval_time:.2f} seconds')
            eval_success = True
        except Exception as e:
            print(f'\n✗ Evaluation failed: {e}')
            eval_success = False
            results = None
            eval_time = 0
    else:
        print('\n⚠ Skip evaluation (training not completed)')
        eval_success = False
        results = None
        eval_time = 0
    
    # Step 3: Generate prediction visualization
    if eval_success:
        vis_success = run_visualization()
    else:
        print('\n⚠ Skip prediction visualization (evaluation not completed)')
        vis_success = False
    
    # Step 4: Generate metrics visualization
    if eval_success:
        metrics_vis_success = run_metrics_visualization()
    else:
        print('\n⚠ Skip metrics visualization (evaluation not completed)')
        metrics_vis_success = False
    
    # Summary
    total_time = time.time() - total_start_time
    print('\n' + '='*60)
    print('Complete process summary')
    print('='*60)
    
    if train_success:
        print(f'✓ Training time: {train_time:.2f} seconds ({train_time/60:.2f} minutes)')
    else:
        print(f'✗ Training: failed')
    
    if eval_success:
        print(f'✓ Evaluation time: {eval_time:.2f} seconds')
    else:
        print(f'✗ Evaluation: failed')
    
    if vis_success:
        print(f'✓ Prediction visualization: completed')
    else:
        print(f'⚠ Prediction visualization: skip or failed')
    
    if metrics_vis_success:
        print(f'✓ Metrics visualization: completed')
    else:
        print(f'⚠ Metrics visualization: skip or failed')
    
    print(f'\nTotal time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)')
    
    if results:
        print('\nFinal performance metrics (test set):')
        print(f'  mAP@0.5: {results["test"]["mAP@0.5"]:.4f}')
        print(f'  mAP@0.5:0.95: {results["test"]["mAP@0.5:0.95"]:.4f}')
        print(f'  Precision: {results["test"]["precision"]:.4f}')
        print(f'  Recall: {results["test"]["recall"]:.4f}')
        print(f'  F1 Score: {results["test"]["f1_score"]:.4f}')
        print(f'  Accuracy: {results["test"]["accuracy"]:.4f}')
        print(f'  AUC: {results["test"]["auc"]:.4f}')
    
    print('\nGenerated files:')
    if train_success:
        print('  - faster_rcnn_final.pth (final model)')
        print('  - faster_rcnn_checkpoint_epoch_X.pth (checkpoint)')
    if eval_success:
        print('  - evaluation_results.json (evaluation results)')
        print('  - evaluation_summary.csv (CSV overview)')
        print('  - ap_per_class_*@0.5.csv, ap_per_class_*@0.5:0.95.csv (AP per class)')
    if vis_success:
        print('  - predictions/test/*.jpg (prediction visualization)')
    if metrics_vis_success:
        print('  - metrics_plots/*.png (metrics charts)')
    
    print('='*60)


if __name__ == '__main__':
    main()

