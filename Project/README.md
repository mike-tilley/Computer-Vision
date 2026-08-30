# README for CAP 5415 Project
- Michael Tilley
- UCFID 1768435
- Fall 2025

## Description
This project implements an autoencoder to break images down into features 
so they may be transported and stored efficiently. 
This project simplistically models how a satellite would capture and image then send it back to Earth. 
It explores how many features work best and the size of the feature
footprint compared to the original image. 
It also implements a client and server to transfer the features in between before decoding.

## Key Components
- autoencoder.py
  - This file contains all the model classes
- constants.py
  - shared constants between all files
  - Contains LATENT_FEATURE_SIZE which controls how many features are stored
- train_model.py
  - trains the autoencoder 
  - saves the autoencoders weights in a 'model_weights_<LATENT_FEATURE_SIZE>.pth file'
- satellite.py
  - Contains the client and encoder
  - Loads model weights in based on constants LATENT_FEATURE_SIZE
  - Testing images are passed from the satellites camera to the satellite to be encoded and then via the client socket to send to the server
- ground_server.py
  - contains the server and decoder
  - Loads model weights in based on constants LATENT_FEATURE_SIZE
  - listens for incoming image features from the satellite then decodes them

## DATA Set
The torchvision MNIST

## Environment set up
- create a python environment if necessary
- source the target python environment
- install the requirements.txt
  - pip install -r requirements.txt

## Sample Summary of execution
### To Train Model
- Adjust LATENT_FEATURE_SIZE in constants.py if desired
- In a terminal with the environment sourced execute 'python train_model.py'
  - This should output the trained model weights 
  
### Running Satellite and Ground Server
- In a terminal with the environment sourced execute 'python ground_server.py'
- In a terminal with the environment sourced execute 'python satellite.py'
    - The satellite will send encoded features to the ground server for decoding
    - 'ctl C' in each terminal will kill the running python file and stop any background processes gracefully
    - The output will log files, and a sample of reconstructed images
