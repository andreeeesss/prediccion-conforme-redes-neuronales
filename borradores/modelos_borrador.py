import torch  # Librería general
import torch.nn as nn # Específica de redes neuronales
import torchvision.datasets  # Datos de vision por computador
from torch.utils.data import DataLoader
import torch.optim as optim
import numpy as np
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from torch.utils.data import random_split
from torch.nn import Module
from collections import OrderedDict


datos = torchvision.datasets.MNIST("/content", download=True, transform=transforms.ToTensor())
dataloader = DataLoader(datos, batch_size=16)  # num_workers = disponibles/2 en CPU

#Cojo 2/3 para entrenamiento y 1/3 para la validación
total_size = len(datos)
train_size = int(2/3 * total_size)
val_size = int(1/3 * total_size)

# The remaining data will be unused
remaining_size = total_size - train_size - val_size #Esto sale cero porque lo cojo todo en principio

# Split the dataset
train_dataset, val_dataset, _ = random_split(datos, [train_size, val_size, remaining_size])

# Create DataLoaders for the new datasets
train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=False)

print(f"Training set size: {len(train_dataset)}")
print(f"Validation set size: {len(val_dataset)}")
print(f"Unused data size: {remaining_size}")

def train(train_dataloader, val_dataloader, model, total_epochs, criterion, optimizer):

  losses_t = []
  conf_matrices_t = []
  losses_v = []          #Cre las variables que me recogen la vilidacion
  conf_matrices_v = []

  # device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
  # model = model.to(device) # en GPU, cambiar opción en Entorno de Ejecución

  for i in range(total_epochs):
    running_loss_train = 0
    train_mat = np.zeros((10, 10), dtype=int)

    # Primer paso: Entrenar
    model.train()
    for data, labels in train_dataloader:
      # data = data.to(device)
      # labels = labels.to(device)

      # Inicializar el gradiente
      optimizer.zero_grad()

      # Clasificamos los datos correspondientes
      outputs = model(data)

      # Calculamos pérdida y actualizamos pesos
      loss = criterion(outputs, labels)
      loss.backward()
      optimizer.step()

      # Almacenamos pérdida y matriz de confusión
      running_loss_train += loss.detach().numpy()
      train_mat += calcular_mat_conf(labels, outputs)

    losses_t.append(running_loss_train / len(train_dataloader))
    conf_matrices_t.append(train_mat)

    # Segundo paso: Validar
    running_loss_val = 0
    val_mat = np.zeros((10, 10), dtype=int)
    model.eval()
    with torch.no_grad(): # Desactivar el cálculo de gradientes para la validación
      for data, labels in val_dataloader:
        # data = data.to(device)
        # labels = labels.to(device)

        outputs = model(data)
        loss = criterion(outputs, labels)

        running_loss_val += loss.detach().numpy()
        val_mat += calcular_mat_conf(labels, outputs)

    losses_v.append(running_loss_val / len(val_dataloader))
    conf_matrices_v.append(val_mat)

   # if (i+1)%25 == 0 or i == total_epochs -1: # Print at intervals or at the end
    print(f'Época: {i+1}/{total_epochs} - Pérdida train {losses_t[i]:.3f} - Pérdida val {losses_v[i]:.3f}')

  losses = {'train': losses_t, 'val': losses_v}

  return losses, conf_matrices_t, conf_matrices_v

#Es la funcion que me calcula la matriz dde confusion

def calcular_mat_conf(labels, outputs):
# Convert outputs to a PyTorch tensor if it's a NumPy array
  if isinstance(outputs, np.ndarray):
    outputs = torch.from_numpy(outputs)

  # Get the predicted class for each sample (the one with the highest probability)
  _, predicted = torch.max(outputs, 1)

  # Convert tensors to numpy arrays for easier iteration and indexing
  labels_np = labels.cpu().numpy()
  predicted_np = predicted.cpu().numpy()

  # Determine the number of classes from the model's output shape
  num_classes = outputs.shape[1] # Esto es diez por la salido del modelo

  # Initialize confusion matrix with zeros (num_classes x num_classes)
  conf_matrix = np.zeros((num_classes, num_classes), dtype=int)

  # Populate the confusion matrix
  for t, p in zip(labels_np, predicted_np):
      conf_matrix[t, p] += 1

  return conf_matrix

#modelo convolucional
class LeNet5(Module):
  def __init__(self, *args, **kwargs):
    super(LeNet5, self).__init__()

    block1 = [('c1', nn.Conv2d(1, 6, kernel_size=(5, 5))),
              ('relu1', nn.ReLU()),
              ('s2', nn.MaxPool2d(kernel_size=(2, 2), stride=2))]

    block2 = [('c3', nn.Conv2d(6, 16, kernel_size=(5, 5))),
              ('relu3', nn.ReLU()),
              ('s4', nn.MaxPool2d(kernel_size=(2, 2), stride=2))]

    block3 = [('c5', nn.Conv2d(16, 120, kernel_size=(4, 4))), # Changed kernel size from (5,5) to (4,4)
              ('relu5', nn.ReLU())]

    blocks = block1 + block2 + block3

    self.convnet = nn.Sequential(OrderedDict(blocks))

    input_layer = [('f6', nn.Linear(120, 84)),
                   ('relu6', nn.ReLU())]

    output_layer = [('f7', nn.Linear(84, 10)),
                    ('sig7', nn.LogSoftmax(dim=-1))]
    layers = input_layer + output_layer

    self.fc = nn.Sequential(OrderedDict(layers))

  def forward(self, batch_img):
    bs = batch_img.size(0)
    o1 = self.convnet(batch_img)
    resized = o1.view(bs, -1)
    predictions = self.fc(resized)

    return predictions
  

modelo_convo = LeNet5()

func_perd = nn.CrossEntropyLoss()
algoritmo_opt = optim.SGD(modelo_convo.parameters(), lr=0.1, momentum=0.6)

losses, conf_matrices_t, conf_matrices_v = train(train_dataloader, val_dataloader, modelo_convo, 1, func_perd, algoritmo_opt)