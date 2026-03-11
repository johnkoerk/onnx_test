import torch
import onnx

from inference_model import NeuralNetwork

def main():
  pytorch_model = NeuralNetwork(100, 128, 3)
  pytorch_model.load_state_dict(torch.load('pytorch_model.pt'))
  pytorch_model.eval()
  dummy_input = torch.zeros(1, 100)
  torch.onnx.export(
      pytorch_model,
      dummy_input,
      'onnx_model.onnx',
      input_names=['input'],
      output_names=['output'],
      verbose=True,
  )

  # Re-save with weights embedded in a single file (no external .data file)
  model = onnx.load('onnx_model.onnx', load_external_data=True)
  onnx.save(model, 'onnx_model.onnx')


if __name__ == '__main__':
  main()