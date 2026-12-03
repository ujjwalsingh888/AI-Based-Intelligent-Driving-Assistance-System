import os
os.environ["JETSON_MODEL_NAME"] = "JETSON_ORIN_NANO"

import threading
import struct
import time

import cv2
import numpy as np
import tensorrt as trt

from cuda import cudart
from flask import Flask, Response, render_template_string

import Jetson.GPIO as GPIO
from rplidar import RPLidar


# ============================================================
# CONFIGURATION
# ============================================================

# ---------- PS4 ----------
JOYSTICK = "/dev/input/js0"

AXIS_X = 0
AXIS_Y = 1

DEADZONE = 8000


# ---------- RPLIDAR ----------
LIDAR_PORT = "/dev/ttyUSB0"

STOP_DISTANCE = 500
CLEAR_DISTANCE = 700


# ---------- CAMERA / AI ----------
ENGINE_PATH = "/home/vijay/ros2_ws/experiment3_final_mobilenetv2.engine"

CAMERA_PATH = "/dev/video0"

HOST = "0.0.0.0"
PORT = 5000


CLASS_NAMES = [
    "Auto Rickshaws",
    "Bikes",
    "Cars",
    "Motorcycles",
    "human",
    "unknown",
]


DISPLAY_NAMES = {
    "Auto Rickshaws": "AUTO RICKSHAW",
    "Bikes": "BIKE",
    "Cars": "CAR",
    "Motorcycles": "BIKE",
    "human": "HUMAN",
    "unknown": "UNKNOWN",
}


# ============================================================
# MOTOR GPIO
# ============================================================

IN1 = 29
IN2 = 31
IN3 = 15
IN4 = 7


GPIO.setwarnings(False)
GPIO.setmode(GPIO.BOARD)


for pin in [IN1, IN2, IN3, IN4]:

    GPIO.setup(
        pin,
        GPIO.OUT,
        initial=GPIO.LOW
    )


# ============================================================
# GLOBAL VARIABLES
# ============================================================

running = True


# Controller
stick_x = 0
stick_y = 0

controller_ready = False


# LiDAR
front_distance = 99999
rear_distance = 99999

front_blocked = True
rear_blocked = True

lidar_ready = False


# Vehicle
vehicle_state = "STARTING"


# Camera
latest_jpeg = None

camera_status = "Starting AI camera..."

latest_prediction = "Waiting for camera"

camera_ready = False


lock = threading.Lock()


# ============================================================
# FLASK
# ============================================================

app = Flask(__name__)


# ============================================================
# MOTOR FUNCTIONS
# ============================================================

def motors_stop():

    GPIO.output(IN1, GPIO.LOW)
    GPIO.output(IN2, GPIO.LOW)

    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.LOW)


def left_forward():

    GPIO.output(IN1, GPIO.HIGH)
    GPIO.output(IN2, GPIO.LOW)


def left_backward():

    GPIO.output(IN1, GPIO.LOW)
    GPIO.output(IN2, GPIO.HIGH)


def left_stop():

    GPIO.output(IN1, GPIO.LOW)
    GPIO.output(IN2, GPIO.LOW)


def right_forward():

    GPIO.output(IN3, GPIO.HIGH)
    GPIO.output(IN4, GPIO.LOW)


def right_backward():

    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.HIGH)


def right_stop():

    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.LOW)


# ============================================================
# MOVEMENT FUNCTIONS
# ============================================================

def physical_forward():

    left_forward()
    right_forward()


def physical_backward():

    left_backward()
    right_backward()


def physical_forward_left():

    left_stop()
    right_forward()


def physical_forward_right():

    left_forward()
    right_stop()


def physical_backward_left():

    left_stop()
    right_backward()


def physical_backward_right():

    left_backward()
    right_stop()


def turn_left():

    left_backward()
    right_forward()


def turn_right():

    left_forward()
    right_backward()


# ============================================================
# CUDA HELPERS
# ============================================================

def check_cuda(status, operation):

    if int(status) != 0:

        raise RuntimeError(
            f"{operation} failed with CUDA status {status}"
        )


def pointer_value(ptr):

    if hasattr(ptr, "value"):
        return int(ptr.value)

    return int(ptr)


# ============================================================
# PS4 CONTROLLER THREAD
# ============================================================

def controller_thread():

    global stick_x
    global stick_y
    global controller_ready
    global running

    js = None


    try:

        print(
            "Opening PS4 controller:",
            JOYSTICK
        )


        js = open(
            JOYSTICK,
            "rb"
        )


        with lock:

            controller_ready = True


        print(
            "PS4 controller connected"
        )


        while running:

            event = js.read(8)


            if not event:

                raise Exception(
                    "PS4 controller disconnected"
                )


            time_ms, value, event_type, number = struct.unpack(
                "IhBB",
                event
            )


            event_type &= ~0x80


            if event_type == 0x02:

                with lock:

                    if number == AXIS_X:

                        stick_x = value


                    elif number == AXIS_Y:

                        stick_y = value


    except Exception as e:

        print(
            "\nCONTROLLER ERROR:",
            e
        )


        with lock:

            controller_ready = False


        running = False

        motors_stop()


    finally:

        if js is not None:

            try:

                js.close()

            except:

                pass


# ============================================================
# RPLIDAR THREAD
# ============================================================

def lidar_thread():

    global front_distance
    global rear_distance

    global front_blocked
    global rear_blocked

    global lidar_ready
    global running

    lidar = None


    try:

        print(
            "Connecting RPLIDAR..."
        )


        lidar = RPLidar(
            LIDAR_PORT,
            baudrate=115200,
            timeout=3
        )


        print(
            "LIDAR info:",
            lidar.get_info()
        )


        print(
            "LIDAR health:",
            lidar.get_health()
        )


        lidar.start_motor()

        time.sleep(2)


        print(
            "RPLIDAR scanning..."
        )


        for scan in lidar.iter_scans():

            if not running:

                break


            nearest_front = 99999
            nearest_rear = 99999


            for quality, angle, distance in scan:

                if distance <= 0:

                    continue


                # FRONT SECTOR
                if angle >= 330 or angle <= 30:

                    if distance < nearest_front:

                        nearest_front = distance


                # REAR SECTOR
                if 150 <= angle <= 210:

                    if distance < nearest_rear:

                        nearest_rear = distance


            with lock:

                front_distance = nearest_front

                rear_distance = nearest_rear


                # FRONT HYSTERESIS
                if front_blocked:

                    if front_distance > CLEAR_DISTANCE:

                        front_blocked = False


                else:

                    if front_distance < STOP_DISTANCE:

                        front_blocked = True


                # REAR HYSTERESIS
                if rear_blocked:

                    if rear_distance > CLEAR_DISTANCE:

                        rear_blocked = False


                else:

                    if rear_distance < STOP_DISTANCE:

                        rear_blocked = True


                lidar_ready = True


    except Exception as e:

        print(
            "\nLIDAR ERROR:",
            e
        )


        with lock:

            lidar_ready = False


        running = False

        motors_stop()


    finally:

        if lidar is not None:

            try:

                lidar.stop()

            except:

                pass


            try:

                lidar.stop_motor()

            except:

                pass


            try:

                lidar.disconnect()

            except:

                pass


        print(
            "RPLIDAR stopped"
        )


# ============================================================
# VEHICLE CONTROL
# ============================================================

def vehicle_control():

    global running
    global vehicle_state

    last_state = None


    while running:

        with lock:

            x = stick_x
            y = stick_y

            front = front_blocked
            rear = rear_blocked

            lidar_ok = lidar_ready
            controller_ok = controller_ready


        # FAILSAFE
        if not lidar_ok or not controller_ok:

            motors_stop()

            state = "WAITING FOR CONTROLLER/LIDAR"


        # CENTER
        elif abs(x) < DEADZONE and abs(y) < DEADZONE:

            motors_stop()

            state = "STOP"


        # STICK UP
        # DISPLAY = FORWARD
        # PHYSICAL = BACKWARD
        elif y < -DEADZONE:

            if rear:

                motors_stop()

                state = "FORWARD - OBSTACLE STOP"


            else:

                if x < -DEADZONE:

                    physical_backward_left()

                    state = "FORWARD LEFT"


                elif x > DEADZONE:

                    physical_backward_right()

                    state = "FORWARD RIGHT"


                else:

                    physical_backward()

                    state = "FORWARD"


        # STICK DOWN
        # DISPLAY = BACKWARD
        # PHYSICAL = FORWARD
        elif y > DEADZONE:

            if front:

                motors_stop()

                state = "BACKWARD - OBSTACLE STOP"


            else:

                if x < -DEADZONE:

                    physical_forward_left()

                    state = "BACKWARD LEFT"


                elif x > DEADZONE:

                    physical_forward_right()

                    state = "BACKWARD RIGHT"


                else:

                    physical_forward()

                    state = "BACKWARD"


        # LEFT
        elif x < -DEADZONE:

            if front or rear:

                motors_stop()

                state = "LEFT TURN BLOCKED"


            else:

                turn_left()

                state = "LEFT"


        # RIGHT
        elif x > DEADZONE:

            if front or rear:

                motors_stop()

                state = "RIGHT TURN BLOCKED"


            else:

                turn_right()

                state = "RIGHT"


        else:

            motors_stop()

            state = "STOP"


        with lock:

            vehicle_state = state


        if state != last_state:

            print()
            print(
                "===================================="
            )

            print(
                "STATE:",
                state
            )

            print(
                "STICK:",
                x,
                y
            )

            print(
                "===================================="
            )

            last_state = state


        time.sleep(0.02)


# ============================================================
# AI CAMERA THREAD
# ============================================================

def camera_worker():

    global latest_jpeg

    global camera_status
    global latest_prediction

    global camera_ready

    camera = None

    d_input = None
    d_output = None
    stream = None


    try:

        print(
            "Loading TensorRT engine..."
        )


        logger = trt.Logger(
            trt.Logger.WARNING
        )


        runtime = trt.Runtime(
            logger
        )


        with open(
            ENGINE_PATH,
            "rb"
        ) as f:

            engine = runtime.deserialize_cuda_engine(
                f.read()
            )


        if engine is None:

            raise RuntimeError(
                "Could not load TensorRT engine"
            )


        context = engine.create_execution_context()


        if context is None:

            raise RuntimeError(
                "Could not create TensorRT execution context"
            )


        # ====================================================
        # FIND INPUT / OUTPUT
        # ====================================================

        inputs = []
        outputs = []


        for i in range(
            engine.num_io_tensors
        ):

            name = engine.get_tensor_name(i)


            if (
                engine.get_tensor_mode(name)
                ==
                trt.TensorIOMode.INPUT
            ):

                inputs.append(name)


            else:

                outputs.append(name)


        if (
            len(inputs) != 1
            or
            len(outputs) != 1
        ):

            raise RuntimeError(
                f"Expected one input/output; got {inputs}, {outputs}"
            )


        input_name = inputs[0]
        output_name = outputs[0]


        input_shape = tuple(
            engine.get_tensor_shape(
                input_name
            )
        )


        if any(
            d < 0
            for d in input_shape
        ):

            accepted = context.set_input_shape(
                input_name,
                (1, 224, 224, 3)
            )


            if not accepted:

                raise RuntimeError(
                    "TensorRT rejected input shape"
                )


        input_shape = tuple(
            context.get_tensor_shape(
                input_name
            )
        )


        output_shape = tuple(
            context.get_tensor_shape(
                output_name
            )
        )


        if input_shape != (
            1,
            224,
            224,
            3
        ):

            raise RuntimeError(
                f"Unexpected input shape: {input_shape}"
            )


        if any(
            d < 0
            for d in output_shape
        ):

            raise RuntimeError(
                f"Unresolved output shape: {output_shape}"
            )


        input_dtype = trt.nptype(
            engine.get_tensor_dtype(
                input_name
            )
        )


        output_dtype = trt.nptype(
            engine.get_tensor_dtype(
                output_name
            )
        )


        if (
            np.prod(output_shape)
            !=
            len(CLASS_NAMES)
        ):

            raise RuntimeError(
                f"Expected 6 output scores, got shape {output_shape}"
            )


        input_bytes = (
            int(np.prod(input_shape))
            *
            np.dtype(
                input_dtype
            ).itemsize
        )


        output_bytes = (
            int(np.prod(output_shape))
            *
            np.dtype(
                output_dtype
            ).itemsize
        )


        # ====================================================
        # CUDA MEMORY
        # ====================================================

        result, input_ptr = cudart.cudaMalloc(
            input_bytes
        )


        check_cuda(
            result,
            "Allocate input GPU memory"
        )


        d_input = pointer_value(
            input_ptr
        )


        result, output_ptr = cudart.cudaMalloc(
            output_bytes
        )


        check_cuda(
            result,
            "Allocate output GPU memory"
        )


        d_output = pointer_value(
            output_ptr
        )


        result, stream_ptr = cudart.cudaStreamCreate()


        check_cuda(
            result,
            "Create CUDA stream"
        )


        stream = pointer_value(
            stream_ptr
        )


        if not context.set_tensor_address(
            input_name,
            d_input
        ):

            raise RuntimeError(
                "Could not set TensorRT input address"
            )


        if not context.set_tensor_address(
            output_name,
            d_output
        ):

            raise RuntimeError(
                "Could not set TensorRT output address"
            )


        # ====================================================
        # OPEN CAMERA
        # ====================================================

        print(
            "Opening camera:",
            CAMERA_PATH
        )


        camera = cv2.VideoCapture(
            CAMERA_PATH,
            cv2.CAP_V4L2
        )


        if not camera.isOpened():

            raise RuntimeError(
                f"Could not open camera {CAMERA_PATH}"
            )


        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            640
        )


        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            480
        )


        with lock:

            camera_status = "AI camera running"

            camera_ready = True


        print(
            "TensorRT camera inference started"
        )


        # ====================================================
        # CAMERA LOOP
        # ====================================================

        while running:

            ret, frame = camera.read()


            if not ret:

                with lock:

                    camera_status = "Camera frame unavailable"

                time.sleep(0.1)

                continue


            # =================================================
            # PREPROCESS
            # =================================================

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )


            resized = cv2.resize(
                rgb,
                (224, 224)
            )


            image = (
                resized.astype(
                    np.float32
                )
                /
                127.5
                -
                1.0
            )


            image = np.ascontiguousarray(
                image[None, ...],
                dtype=input_dtype
            )


            # =================================================
            # INPUT -> GPU
            # =================================================

            result = cudart.cudaMemcpy(
                d_input,
                image.ctypes.data,
                input_bytes,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            )[0]


            check_cuda(
                result,
                "Copy camera frame to GPU"
            )


            # =================================================
            # INFERENCE
            # =================================================

            if not context.execute_async_v3(
                stream
            ):

                raise RuntimeError(
                    "TensorRT inference failed"
                )


            result = cudart.cudaStreamSynchronize(
                stream
            )[0]


            check_cuda(
                result,
                "Synchronize inference"
            )


            # =================================================
            # OUTPUT -> CPU
            # =================================================

            prediction = np.empty(
                output_shape,
                dtype=output_dtype
            )


            result = cudart.cudaMemcpy(
                prediction.ctypes.data,
                d_output,
                output_bytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            )[0]


            check_cuda(
                result,
                "Copy predictions to CPU"
            )


            # =================================================
            # CLASSIFICATION
            # =================================================

            scores = prediction.reshape(-1)


            idx = int(
                np.argmax(scores)
            )


            confidence = float(
                scores[idx]
            )


            model_class = CLASS_NAMES[idx]


            label = DISPLAY_NAMES.get(
                model_class,
                "UNKNOWN"
            )


            prediction_text = (
                f"{label} "
                f"({confidence * 100:.1f}%)"
            )


            with lock:

                state = vehicle_state


            # =================================================
            # CAMERA OVERLAY
            # ONLY:
            #
            # Prediction
            # Confidence
            # Vehicle State
            # =================================================

            cv2.rectangle(
                frame,
                (10, 10),
                (620, 120),
                (0, 0, 0),
                -1
            )


            cv2.putText(
                frame,
                f"Prediction: {label}",
                (22, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )


            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.1f}%",
                (22, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )


            cv2.putText(
                frame,
                f"Vehicle: {state}",
                (22, 108),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (0, 255, 255),
                2
            )


            # =================================================
            # JPEG ENCODE
            # =================================================

            ok, encoded = cv2.imencode(
                ".jpg",
                frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    80
                ]
            )


            if ok:

                with lock:

                    latest_jpeg = encoded.tobytes()

                    latest_prediction = prediction_text


    except Exception as exc:

        message = (
            f"AI camera error: {exc}"
        )


        print(
            message
        )


        with lock:

            camera_status = message

            camera_ready = False


    finally:

        if camera is not None:

            camera.release()


        if stream is not None:

            try:

                cudart.cudaStreamSynchronize(
                    stream
                )


                cudart.cudaStreamDestroy(
                    stream
                )


            except:

                pass


        for ptr in (
            d_input,
            d_output
        ):

            if ptr is not None:

                try:

                    cudart.cudaFree(
                        ptr
                    )

                except:

                    pass


        print(
            "Camera worker stopped"
        )


# ============================================================
# WEB PAGE
# ============================================================

PAGE = """
<!doctype html>

<html lang="en">

<head>

<meta charset="utf-8">

<meta
    name="viewport"
    content="width=device-width, initial-scale=1"
>

<title>
AI Driver Assistance System
</title>

<style>

body {
    margin: 0;
    padding: 24px;

    background: #111827;
    color: #f9fafb;

    font-family: Arial, sans-serif;

    text-align: center;
}


main {
    max-width: 1000px;

    margin: auto;
}


h1 {
    font-size: 28px;

    margin-bottom: 20px;
}


img {
    display: block;

    width: 100%;
    height: auto;

    border-radius: 12px;

    background: #000;
}


.note {
    color: #9ca3af;

    font-size: 13px;

    margin-top: 18px;
}

</style>

</head>


<body>


<main>


<h1>
AI-Based Intelligent Driver Assistance System
</h1>


<img
    src="/video_feed"
    alt="Live AI camera feed"
>


<div class="note">

TensorRT MobileNetV2 inference running locally
on NVIDIA Jetson Orin Nano.

</div>


</main>


</body>

</html>
"""


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def index():

    return render_template_string(
        PAGE
    )


@app.route("/video_feed")
def video_feed():

    def generate():

        while running:

            with lock:

                frame = latest_jpeg


            if frame is None:

                time.sleep(0.1)

                continue


            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                +
                frame
                +
                b"\r\n"
            )


            time.sleep(0.02)


    return Response(

        generate(),

        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# ============================================================
# FLASK THREAD
# ============================================================

def flask_worker():

    print()
    print(
        "Dashboard:"
    )

    print(
        f"http://localhost:{PORT}"
    )

    print()


    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
        use_reloader=False
    )


# ============================================================
# MAIN
# ============================================================

try:

    motors_stop()


    print()

    print(
        "========================================="
    )

    print(
        " AI-BASED INTELLIGENT DRIVER ASSISTANCE"
    )

    print(
        "========================================="
    )


    print()

    print(
        "Controller:",
        JOYSTICK
    )


    print(
        "RPLIDAR   :",
        LIDAR_PORT
    )


    print(
        "Camera    :",
        CAMERA_PATH
    )


    print(
        "AI Engine :",
        ENGINE_PATH
    )


    print()

    print(
        "Stick UP    = FORWARD"
    )

    print(
        "Stick DOWN  = BACKWARD"
    )

    print(
        "Stick LEFT  = LEFT"
    )

    print(
        "Stick RIGHT = RIGHT"
    )

    print(
        "Center      = STOP"
    )


    print()

    print(
        "Stop distance :",
        STOP_DISTANCE,
        "mm"
    )


    print(
        "Clear distance:",
        CLEAR_DISTANCE,
        "mm"
    )


    print()

    print(
        f"Dashboard: http://localhost:{PORT}"
    )


    print()

    print(
        "Ctrl+C = Emergency stop"
    )

    print()


    controller_worker = threading.Thread(
        target=controller_thread,
        daemon=True
    )


    lidar_worker = threading.Thread(
        target=lidar_thread,
        daemon=True
    )


    vehicle_worker = threading.Thread(
        target=vehicle_control,
        daemon=True
    )


    ai_camera_worker = threading.Thread(
        target=camera_worker,
        daemon=True
    )


    web_worker = threading.Thread(
        target=flask_worker,
        daemon=True
    )


    controller_worker.start()

    lidar_worker.start()

    vehicle_worker.start()

    ai_camera_worker.start()

    web_worker.start()


    while running:

        time.sleep(0.5)


except KeyboardInterrupt:

    print(
        "\nEMERGENCY STOP"
    )

    running = False


finally:

    running = False

    motors_stop()

    time.sleep(0.5)

    GPIO.cleanup()


    print()

    print(
        "MOTORS STOPPED"
    )

    print(
        "GPIO CLEANED"
    )

    print(
        "PROGRAM EXITED"
    )