import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from IPython import display
display.clear_output()

from ultralytics import YOLO
from IPython.display import Image, display

from roboflow import Roboflow

from dotenv import load_dotenv

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

script_dir = os.path.dirname(os.path.abspath(__file__))
dotenv_path = os.path.join(script_dir, 'API.txt')
load_dotenv(dotenv_path)
api_key = os.getenv("ROBOFLOW_API_KEY")

custom_model_path = "C:/Users/eehit/Desktop/RoboticsECSE/Research/AMP_MigrationVision/Cable_Detection/runs/segment/train/weights/best.pt"
model = YOLO(custom_model_path)

rf = Roboflow(api_key=api_key)
project = rf.workspace("giuseppe-x8ycy").project("cable-segmentation-w65qh")
version = project.version(2)
dataset = version.download("yolov8")

if __name__ == '__main__':

    training_test = model.train(
        data=os.path.join(dataset.location, "data.yaml"),
        epochs=15,      
        imgsz=640,
        device=0,
        batch=8     
    )
