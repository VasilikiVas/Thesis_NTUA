# Thesis_NTUA

A comprehensive research repository containing implementations of various deep learning models for video analysis and action recognition tasks, based on research presented at EUSIPCO 2021.

## Overview

This repository contains the code and implementations developed for a thesis project at the National Technical University of Athens (NTUA). The project explores different neural network architectures for processing temporal and spatial video data to advance action recognition and video understanding.

## Research Paper & Thesis

This work is based on the research paper and full thesis:

### **Research Paper**
- **Conference**: European Signal Processing Conference 2021
- **Paper**: [Available on EUSIPCO](https://eurasip.org/Proceedings/Eusipco/Eusipco2021/pdfs/0001431.pdf)

### **Full Thesis Text**
- **Title**: [Thesis on Video Action Recognition using Deep Learning Models]
- **Repository**: [NTUA DSpace Repository](http://artemis.cslab.ece.ntua.gr:8080/jspui/handle/123456789/17920)
- **Institution**: National Technical University of Athens (NTUA)

## Project Structure

The repository is organized into the following directories, each implementing a different model architecture:

### **C3D_Vasileiou**
Implementation of 3D Convolutional Neural Networks (C3D) for video classification and action recognition. C3D models extend 2D convolutions to 3D to capture spatiotemporal features from video frames.

### **General_Vasileiou**
General utilities, helper functions, and common components shared across different model implementations, including:
- Data preprocessing utilities
- Evaluation metrics
- Common configurations
- Helper functions

### **I3D_Vasileiou**
Implementation of Inflated 3D ConvNets (I3D), which inflate pre-trained 2D models into 3D models for improved video understanding with transfer learning benefits.

### **LSTM_Vasileiou**
Recurrent Neural Network implementations using Long Short-Term Memory (LSTM) networks for sequential video data processing and temporal analysis.

### **TRN_Vasileiou**
Temporal Relation Networks (TRN) implementation for learning temporal relationships in video sequences through segment-based analysis.

## Technologies

- **Language**: Python
- **Primary Libraries**: TensorFlow/Keras, PyTorch (common deep learning frameworks)
- **Focus**: Video analysis, action recognition, temporal modeling

## Key Models Included

1. **C3D** - 3D Convolutional Networks for spatiotemporal feature extraction
2. **I3D** - Inflated 3D ConvNets with transfer learning capabilities
3. **LSTM** - Recurrent networks for temporal sequence modeling
4. **TRN** - Temporal Relation Networks for learning temporal dynamics

## Thesis Presentation

A thesis presentation is included: `Vasileiou_Thesis_Presentation.pdf`

## Getting Started

1. Clone the repository:
```bash
git clone https://github.com/VasilikiVas/Thesis_NTUA.git
cd Thesis_NTUA
```

2. Install required dependencies (specific requirements will vary by model):
```bash
pip install -r requirements.txt  # if available
```

3. Explore each model directory for specific implementation details and usage instructions.

## Usage

Each model directory contains its own implementation. Refer to individual directories for:
- Training scripts
- Model configuration
- Data preprocessing utilities
- Evaluation metrics
- Example usage and notebooks

## Methodology

This research compares multiple deep learning approaches for video understanding:
- **Spatial-Temporal Models**: C3D and I3D for direct 3D feature extraction
- **Sequential Models**: LSTM for temporal sequence analysis
- **Relation-based Models**: TRN for learning temporal dependencies

## Author

**Vasiliki Vasileiou**
- GitHub: [VasilikiVas](https://github.com/VasilikiVas)
- NTUA Thesis Project

## Citation

If you use this code in your research, please cite the EUSIPCO 2021 paper:

```bibtex
@inproceedings{vasileiou2021,
  title={[Your Paper Title]},
  author={Vasileiou, Vasiliki},
  booktitle={Proceedings of the 29th European Signal Processing Conference (EUSIPCO)},
  year={2021}
}
```

For the full thesis, please refer to the [NTUA DSpace Repository](http://artemis.cslab.ece.ntua.gr:8080/jspui/handle/123456789/17920).

## License

Specify your license here (e.g., MIT, Apache 2.0, etc.)

## Acknowledgments

- National Technical University of Athens (NTUA)
- EUSIPCO 2021 Conference
- [Thesis Advisor/Supervisors]

## Related Resources

- **NTUA Repository**: [NTUA DSpace](http://artemis.cslab.ece.ntua.gr:8080/jspui/)
- **EUSIPCO Conference**: [https://eusipco2021.org/](https://eusipco2021.org/)

---

*Last Updated: June 2026*
