# AI-Based Intelligent Driving Assistance System Using Edge AI

A research prototype exploring AI-assisted driving, obstacle avoidance, and edge computing using a wheeled robotic vehicle powered by the NVIDIA Jetson Orin Nano Super.

The system combines deep learning-based road-user classification with LiDAR-based obstacle detection and manual vehicle control, demonstrating the use of edge AI for intelligent driving assistance.

## Overview

The project implements an AI-assisted robotic vehicle with two primary subsystems:

1. **AI-Based Vehicle Classification:** A MobileNetV2 model classifies road users into six categories. The model is deployed using NVIDIA TensorRT and CUDA for inference on the Jetson platform.
2. **LiDAR-Based Obstacle Avoidance:** An RPLIDAR A1 continuously monitors front and rear obstacle zones and prevents vehicle movement toward detected obstacles.

A DualShock 4 controller provides manual vehicle control, while a Flask-based web dashboard displays the live camera feed, classification prediction, confidence score, and vehicle state.

The LiDAR safety mechanism operates independently in the background and controls the motor safety logic.

## System Architecture

The system consists of the following modules:

- **Camera:** Captures live images using a USB webcam.
- **MobileNetV2:** Classifies road users into six categories.
- **TensorRT and CUDA:** Accelerate model inference on the NVIDIA Jetson platform.
- **RPLIDAR A1:** Measures obstacle distances in front and rear detection sectors.
- **PS4 Controller:** Provides manual movement commands.
- **Safety Logic:** Blocks movement when obstacles are detected within configured distance thresholds.
- **Motor Control:** Controls the DC motors through an L298N motor driver and Jetson GPIO.
- **Flask Dashboard:** Displays the live camera feed and system status through a browser.

## Hardware Components

- NVIDIA Jetson Orin Nano Super Developer Kit
- RPLIDAR A1 laser scanner
- Logitech USB webcam
- L298N motor driver
- Two DC gear motors
- DualShock 4 controller
- Wheeled robot chassis

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- NVIDIA TensorRT
- CUDA
- OpenCV
- NumPy
- Flask
- Jetson.GPIO
- RPLIDAR SDK

## Vehicle Classification

The system uses a MobileNetV2-based image classification model trained to recognize six categories:

1. Auto Rickshaws
2. Bikes
3. Cars
4. Motorcycles
5. Human
6. Unknown

The model notebook reports approximately **99.37% validation accuracy** after fine-tuning.

The trained model is deployed through a TensorRT engine for inference on the NVIDIA Jetson Orin Nano.

The camera pipeline performs image preprocessing, GPU inference, classification, and confidence-score extraction. The resulting information is displayed on the Flask dashboard.

*Note: The reported validation accuracy is not a guarantee of real-world classification performance.*

## LiDAR-Based Obstacle Avoidance

The RPLIDAR A1 monitors two detection sectors:

- Front sector: 330°–30°
- Rear sector: 150°–210°

The obstacle safety logic uses two distance thresholds:

| Distance | System Behaviour |
|---|---|
| Below 500 mm | Blocks movement in the corresponding direction |
| Between 500 mm and 700 mm | Maintains the previous blocked/unblocked state |
| Above 700 mm | Releases the corresponding direction |

This hysteresis mechanism helps prevent rapid stop-start switching when an obstacle is close to the threshold.

The LiDAR processing runs in a separate background thread, independently of camera classification.

*These are prototype settings and are not certified safe stopping distances.*

## Manual Vehicle Control

A DualShock 4 controller provides manual movement commands.

The controller supports:

- Forward movement
- Backward movement
- Left and right movement
- Directional turning
- Stop

The motor-control logic checks the LiDAR safety state before allowing movement. If the controller or LiDAR subsystem is unavailable, the system enters a fail-safe stop state.

## Web Dashboard

A Flask-based web interface provides access to the live camera feed.

The camera overlay displays three parameters:

- **Prediction:** Classified road-user category.
- **Confidence:** Model output score.
- **Vehicle:** Current vehicle state.

The dashboard runs locally on the Jetson and is accessible through a web browser.

## Running the Project

The integrated application is designed to run on the NVIDIA Jetson Orin Nano environment with the required hardware and software dependencies installed.

### 1. Navigate to the ROS 2 workspace

```bash
cd ~/ros2_ws
```

### 2. Run the application

```bash
python3 adas_full_system.py
```

### 3. Open the dashboard

Open a browser on the Jetson and visit:

```text
http://localhost:5000
```

The dashboard displays the live camera feed with classification and vehicle-state information.

### Configuration

Before running the application, ensure the hardware configuration matches your setup.

Important configuration parameters in `adas_full_system.py` include:

| Parameter | Default Configuration |
|---|---|
| PS4 Controller | `/dev/input/js0` |
| LiDAR Port | `/dev/ttyUSB0` |
| Camera | `/dev/video0` |
| Stop Distance | 500 mm |
| Clear Distance | 700 mm |
| Dashboard Port | 5000 |

The TensorRT engine path must also be updated to match its location on the Jetson device.

## Safety Disclaimer

This project is an academic research prototype and is not a certified automotive driver-assistance system.

The camera-based classification module operates independently of the LiDAR-based motor safety mechanism. The prototype should not be used in real-world road traffic or relied upon as a replacement for certified vehicle safety systems.

## Authors

- Vijay Wankhede
- Rajat Bhati
- Ujjwal Singh

**Department of Electronics and Electrical Engineering**  
MIT World Peace University, Pune, India
