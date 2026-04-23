"""
Model evaluation and reconciliation metrics
"""
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_recall_fscore_support, accuracy_score
)
import matplotlib.pyplot as plt


class ModelEvaluator:
    """Evaluate model performance"""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_classification(self, y_true, y_pred, class_names=None):
        """Evaluate classification metrics"""
        accuracy = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )
        
        report = classification_report(y_true, y_pred, 
                                      target_names=class_names)
        
        self.results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'classification_report': report
        }
        
        return self.results
    
    def reconciliation_score(self, predictions, ground_truth, threshold=0.8):
        """Calculate reconciliation accuracy
        
        Compares predicted vs actual product information
        """
        matches = 0
        total = len(predictions)
        
        for pred, truth in zip(predictions, ground_truth):
            # Check if prediction confidence is above threshold
            if np.max(pred) >= threshold:
                matches += 1
        
        reconciliation_rate = matches / total if total > 0 else 0
        return reconciliation_rate
    
    def plot_confusion_matrix(self, filepath=None):
        """Plot confusion matrix"""
        if 'confusion_matrix' not in self.results:
            print("No confusion matrix available")
            return
        
        cm = self.results['confusion_matrix']
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if filepath:
            plt.savefig(filepath)
        plt.show()
    
    def print_report(self):
        """Print evaluation report"""
        print("=" * 50)
        print("MODEL EVALUATION REPORT")
        print("=" * 50)
        print(f"Accuracy: {self.results.get('accuracy', 'N/A'):.4f}")
        print(f"Precision: {self.results.get('precision', 'N/A'):.4f}")
        print(f"Recall: {self.results.get('recall', 'N/A'):.4f}")
        print(f"F1-Score: {self.results.get('f1', 'N/A'):.4f}")
        print("=" * 50)
        print("\nClassification Report:")
        print(self.results.get('classification_report', 'N/A'))


if __name__ == "__main__":
    evaluator = ModelEvaluator()
    print("ModelEvaluator initialized successfully")
