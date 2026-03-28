import splitfolders
import os

def prepare_dataset():
    input_folder = os.path.join(os.path.dirname(__file__), '..', 'data')
    output_folder = os.path.join(os.path.dirname(__file__), '..', 'dataset')
    
    # Check if data exists
    if not os.path.exists(input_folder):
        print(f"Error: Could not find the input folder at {input_folder}")
        return
        
    print(f"Reading from: {input_folder}")
    print(f"Splitting data into: {output_folder}")
    
    # Split with a ratio
    # To split into train, val, and test, use a 3-tuple.
    splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(.7, .2, .1))
    
    print("Dataset successfully split into train, val, and test!")

if __name__ == "__main__":
    prepare_dataset()
