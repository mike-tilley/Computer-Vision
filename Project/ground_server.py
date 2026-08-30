import socket
import numpy as np
import select
import torch
from matplotlib import pyplot as plt

from autoencoder import Autoencoder
from constants import SERVER_HOST, SERVER_PORT, MODEL_WEIGHTS, LOGS_BASE_PATH, LATENT_FEATURE_SIZE, \
    OUTPUT_BASE_PATH
import logging

logging.basicConfig(
    filename=LOGS_BASE_PATH / f'ground_server_{LATENT_FEATURE_SIZE}.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

class GroundServer:
    def init_model(self):
        """Initialize the Autoencoder model"""
        self.model = Autoencoder()
        state_dict = torch.load(MODEL_WEIGHTS, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        logging.info(f"Loaded Model with weights from {MODEL_WEIGHTS}")


    def __init__(self):
        """Initialize a GroundServer object."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logging.info(f"Using {self.device} device")
        self.server = None
        self.model = None
        self.captured = []

    def server_init(self):
        """Initialize the server"""
        self.server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.server.bind((SERVER_HOST, SERVER_PORT))
        logging.info(f"Server listening on {SERVER_HOST}:{SERVER_PORT}")



def main():
    ground = GroundServer()
    ground.init_model()
    continue_execution = True
    ground.server_init()
    logging.info("Ground Server Started and listening")
    try:
        reconstructed = False
        while continue_execution:
            readable, _, _ = select.select([ground.server], [], [], 1)
            if readable:
                for soc in readable:
                    data, address = soc.recvfrom(15000)
                    # build the features back into numpy then torch tensors
                    logging.info(f"Ground Processing {len(data)} bytes")
                    numpy_array = np.frombuffer(data, dtype=np.float32)
                    features = torch.from_numpy(numpy_array).to(ground.device)
                    features = features.view(-1, LATENT_FEATURE_SIZE)
                    # feed the model the tensor for decoding
                    reconstruction, _ = ground.model(features, encode=False, decode=True)
                    if not reconstructed:
                        # add some images to visualize
                        for batch in reconstruction:
                            ground.captured.append(batch.detach().numpy())
                        reconstructed = True
                    logging.info("Images reconstructed")

    except Exception as e:
        logging.error(f"Error: {e}")
    except KeyboardInterrupt:
        logging.warning("Caught keyboard interrupt")
    finally:
        ground.server.close()
        logging.info("Ground Server Shutdown")
    if ground.captured:
        logging.info("Generating reconstruction")
        sample_size = len(ground.captured) if len(ground.captured) < 10 else 10
        fig, axes = plt.subplots(1, sample_size, figsize=(12, 4))
        for i in range(sample_size):
            axes[i].imshow(ground.captured[i].squeeze(), cmap='gray')
            axes[i].axis('off')
        plt.tight_layout()
        plt.savefig(OUTPUT_BASE_PATH / f'testing_reconstructions_{LATENT_FEATURE_SIZE}.png')
        plt.clf()
    else:
        logging.warning("No Images Captured for reconstruction")

    logging.info(f"Execution Complete after reconstructing {len(ground.captured)} images")

if __name__ == '__main__':
    main()