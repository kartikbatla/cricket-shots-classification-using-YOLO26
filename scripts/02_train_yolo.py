from ultralytics import YOLO
import os

def train_model():
    dataset_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset'))
    
    if not os.path.exists(dataset_path):
        print("Dataset not found! Please run 01_prepare_data.py first.")
        return

    # Load the pre-trained YOLO26 classification model
    # Ensure you have the actual new YOLO26 model file available when running this
    model = YOLO('yolo26n-cls.pt')

    print(f"Starting training on dataset at: {dataset_path}")
    
    # Train the model
    # Adjust 'epochs', 'imgsz', and 'batch' as needed based on your hardware capabilities
    results = model.train(
        data=dataset_path, 
        epochs=10, 
        imgsz=224, 
        batch=16, 
        project='cricket_classifier_runs', 
        name='shot_classification'
    )
    
    print("Training complete! Weights saved in 'cricket_classifier_runs/shot_classification/weights'")

if __name__ == "__main__":
    train_model()
