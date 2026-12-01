# import glob
# import os
# #os.environ["KERAS_BACKEND"] = "torch"

# import re

# import cv2
# import keras
# #import torch
# #from matplotlib import pyplot as plt
# import numpy as np
# import tensorflow as tf

# # from concurrent.futures import interpreter

# model_path_keras = "/home/fizzer/Downloads/model3.2.0.keras"#_nov30_12h00_V3.keras"
# model_path_tflite = "/home/fizzer/Downloads/cnn_model.tflite"
# model_path_torch = "/home/fizzer/Downloads/model.pt"

# input_image = cv2.imread("/home/fizzer/Downloads/empty_character.png", cv2.IMREAD_GRAYSCALE)
# input_array = [np.expand_dims(input_image, axis=-1).astype(np.float32) / 255.0]

# model = keras.saving.load_model(model_path_keras)

# model.summary()
# model.predict(np.array(input_array), verbose=0)
# #model = tf.keras.models.load_model(model_path)
# # model = keras.models.load_model(model_path, compile=False)

# print("Loading model from", model_path_tflite)
# #interpreter = tf.lite.Interpreter(model_path=model_path_tflite)
# #interpreter.allocate_tensors()

# #model = torch.jit.load('/home/fizzer/Downloads/model_v3.pt')#, weights_only=False) #map_location=torch.device('cpu'))
# #model.eval()