import socket
from time import sleep

import torch
from multiprocessing import Process, Queue, Event

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from autoencoder import Autoencoder
from constants import SERVER_HOST, SERVER_PORT, MODEL_WEIGHTS, LOGS_BASE_PATH, LATENT_FEATURE_SIZE
import logging

logging.basicConfig(
    filename=LOGS_BASE_PATH / f'satellite_{LATENT_FEATURE_SIZE}.log',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

class Camera(Process):
    """This class inherits from the multiprocessing.Process class and sends images from a dataset"""
    def load_data(self):
        """Loads the data for the camera."""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))  # Normalize to [-1, 1]
        ])
        test_dataset = datasets.MNIST(
            root='./data',
            train=False,
            download=True,
            transform=transform
        )
        batch_size = 128
        self.data = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    def __init__(self, image_queue=Queue(), stop_signal=Event()):
        """Initializes the camera object."""
        Process.__init__(self)
        self.data = None
        self.image_queue = image_queue
        self.stop_signal = stop_signal
        self.load_data()


    def run(self):
        """Runs the camera Process."""
        logging.info(f"Camera is running")
        try:
            while not self.stop_signal.is_set():
                for data, label in self.data:
                    if self.stop_signal.is_set():
                        break
                    print('Camera Adding image batch to queue')
                    logging.info('Camera Adding image batch to queue')
                    if not (self.image_queue.qsize() > 2):
                        self.image_queue.put(data)
                    sleep(3)
                logging.info(f"Camera No longer Processing Images")
            logging.info("Stopping Camera")
        except Exception as e:
            logging.error(f"Caught exception: {e}")
        finally:
            self.image_queue.put(None)
            logging.info(f"Camera shut down")

class Satellite:
    """Models a satellite with a camera and image encoder"""
    def __init__(self):
        """Initializes the satellite object."""
        self.client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_queue = Queue()
        self.camera_stop_signal = Event()
        self.camera = Camera(image_queue=self.input_queue, stop_signal=self.camera_stop_signal)
        self.model = None

    def init_model(self):
        """Initializes the AutoEncoder model."""
        self.model = Autoencoder()
        state_dict = torch.load(MODEL_WEIGHTS, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

def main():
    logging.info("Starting Satellite Runner.")
    satellite = Satellite()
    satellite.init_model()
    continue_execution = True
    satellite.camera.start()  # start the camera process
    try:
        while continue_execution:
            # check the input queue
            if not satellite.input_queue.empty():
                logging.debug("Satellite processing image from camera")
                images = satellite.input_queue.get_nowait()
                # pass the batch to the model for encoding
                decoded, encoded = satellite.model(x=images, encode=True, decode=False)
                # turn the tensor into bytes
                numpy_array = encoded.detach().numpy()
                data_string = numpy_array.tobytes()
                logging.info(f"Sending feature data size {len(data_string)} bytes to ground")
                print(f"Sending feature data size {len(data_string)} bytes to ground")
                satellite.client.sendto(data_string, (SERVER_HOST, SERVER_PORT))
            else:
                # let the cpus chill
                sleep(.5)

    except Exception as e:
        logging.error(f"Error: {e}")
    except KeyboardInterrupt:
        logging.warning("Caught keyboard interrupt")
    finally:
        satellite.input_queue.put(None)
        satellite.camera_stop_signal.set()
        satellite.camera.join(timeout=5)
        if satellite.camera.is_alive():
            logging.warning(f"Terminating camera process")
            satellite.camera.terminate()
        satellite.client.close()
        logging.info("Satellite shutdown")

    logging.info("Execution Complete")

if __name__ == '__main__':
    main()