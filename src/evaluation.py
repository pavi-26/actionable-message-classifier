import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
from config import OUTPUTS_DIR

class ModelEvaluator:
    """Model evaluation and visualization"""
    
    def __init__(self):
        self.results = {}
        self.confusion_matrices = {}
    
    def evaluate_model(self, y_true, y_pred, y_proba=None, model_name='model'):
        """
        Evaluate a single model
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (for ROC-AUC)
            model_name (str): Name of the model
            
        Returns:
            dict: Evaluation metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0)
        }
        
        # Calculate ROC-AUC if probabilities are provided
        if y_proba is not None:
            try:
                if len(y_proba.shape) > 1:  # Probabilities for both classes
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                else:  # Probabilities for positive class
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
            except:
                metrics['roc_auc'] = None
        
        # Store confusion matrix
        self.confusion_matrices[model_name] = confusion_matrix(y_true, y_pred)
        
        # Store results
        self.results[model_name] = metrics
        
        return metrics
    
    def compare_models(self):
        """
        Compare all models
        
        Returns:
            pd.DataFrame: Comparison DataFrame
        """
        if not self.results:
            return pd.DataFrame()
        
        comparison_df = pd.DataFrame(self.results).T
        return comparison_df.sort_values('f1_score', ascending=False)
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name, save=True):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name (str): Name of the model
            save (bool): Whether to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Non-Actionable', 'Actionable'],
                   yticklabels=['Non-Actionable', 'Actionable'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save:
            # Create outputs directory if it doesn't exist
            OUTPUTS_DIR.mkdir(exist_ok=True)
            plt.savefig(OUTPUTS_DIR / f'confusion_matrix_{model_name}.png', 
                       dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()
    
    def plot_feature_importance(self, importance_df, top_n=20, save=True):
        """
        Plot feature importance
        
        Args:
            importance_df (pd.DataFrame): Feature importance DataFrame
            top_n (int): Number of top features to show
            save (bool): Whether to save the plot
        """
        top_features = importance_df.head(top_n)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Most Important Features')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save:
            OUTPUTS_DIR.mkdir(exist_ok=True)
            plt.savefig(OUTPUTS_DIR / 'feature_importance.png', 
                       dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()
    
    def plot_roc_curves(self, y_true, proba_dict, save=True):
        """
        Plot ROC curves for multiple models
        
        Args:
            y_true: True labels
            proba_dict (dict): Dictionary of model_name: probabilities
            save (bool): Whether to save the plot
        """
        plt.figure(figsize=(10, 8))
        
        for model_name, y_proba in proba_dict.items():
            if y_proba is not None:
                if len(y_proba.shape) > 1:
                    fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
                else:
                    fpr, tpr, _ = roc_curve(y_true, y_proba)
                
                roc_auc = roc_auc_score(y_true, y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba)
                
                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if save:
            OUTPUTS_DIR.mkdir(exist_ok=True)
            plt.savefig(OUTPUTS_DIR / 'roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()
    
    def generate_report(self, comparison_df, output_file='evaluation_report.txt'):
        """
        Generate evaluation report
        
        Args:
            comparison_df (pd.DataFrame): Model comparison DataFrame
            output_file (str): Output file name
            
        Returns:
            str: Report text
        """
        report = "=" * 60 + "\n"
        report += "MODEL EVALUATION REPORT\n"
        report += "=" * 60 + "\n\n"
        
        report += "Overall Performance Comparison:\n"
        report += "-" * 40 + "\n"
        report += comparison_df.to_string() + "\n\n"
        
        report += "Best Model by Metric:\n"
        report += "-" * 40 + "\n"
        
        for metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
            if metric in comparison_df.columns:
                best_model = comparison_df[metric].idxmax()
                best_score = comparison_df[metric].max()
                report += f"- {metric.capitalize()}: {best_model} ({best_score:.4f})\n"
        
        # Save report
        OUTPUTS_DIR.mkdir(exist_ok=True)
        report_path = OUTPUTS_DIR / output_file
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"Report saved to: {report_path}")
        return report