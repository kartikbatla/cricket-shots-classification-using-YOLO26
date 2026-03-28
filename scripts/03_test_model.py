from ultralytics import YOLO
import os

def test_model():
    weights_path = os.path.join(os.path.dirname(__file__), '..','runs', 'classify', 'cricket_classifier_runs', 'shot_classification', 'weights', 'best.pt')
    dataset_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset'))
    
    if not os.path.exists(weights_path):
        print(f"Could not find trained model weights at {weights_path}. Did you run 02_train_yolo.py?")
        return
        
    # Load the best trained model
    model = YOLO(weights_path)
    
    print(f"Evaluating model on test dataset...")
    
    # Validate the model on the testing split
    metrics = model.val(data=dataset_path, split='test')
    
    print(f"Top-1 Accuracy: {metrics.top1:.4f}")
    print(f"Top-5 Accuracy: {metrics.top5:.4f}")
    print("Testing Complete.")

if __name__ == "__main__":
    test_model()
