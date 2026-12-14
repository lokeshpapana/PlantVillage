# 🌿 PlantVillage Leaf Disease Classifier

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Deep learning system for plant disease classification with **leak-free protocol** achieving **94% accuracy** on 19 disease classes.

## 🎯 Key Results

- **94.00% Test Accuracy** with MobileNetV2
- **100% Usable Classes** (all 19 classes ≥ 0.70 recall)
- **18/19 Classes** usable with only 20 images/class
- **Statistical Validation** via 1,000-draw bootstrap

## 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/yourusername/plantvillage-classifier.git
cd plantvillage-classifier

# Install dependencies
pip install -r requirements.txt

# Launch dashboard
streamlit run dashboard/app.py
```

Dashboard opens at `http://localhost:8501`

## 📊 Models & Performance

| Model | Accuracy | Macro-F1 | Params |
|-------|----------|----------|--------|
| **MobileNetV2 Reference** | **94.00%** | **0.9406** | 24K |
| MobileNetV2 Cap 25 | 92.93% | 0.9302 | 24K |
| MobileNetV2 + CBAM | 94.00% | 0.9405 | 229K |
| HSV+LBP Random Forest | 90.53% | 0.9049 | - |
| Profile CNN (1-D) | 66.93% | 0.6605 | 130K |

## 🔬 Methodology

### Leak-Free Protocol
- **Physical leaf-group disjoint** splits (no leaf in both train/test)
- Fixed 243 leaked test images from original dataset
- Two-view bound (max 2 photos per leaf)

### Statistical Rigor
- 1,000-draw leaf-group bootstrap
- 95% confidence intervals for all metrics
- Paired statistical tests

## 📁 Project Structure

```
plantvillage-classifier/
├── src/              # Source code
│   ├── config/       # Configuration
│   ├── data/         # Dataset loaders
│   ├── models/       # Model architectures
│   ├── training/     # Training & evaluation
│   └── utils/        # Utilities
├── dashboard/        # Interactive Streamlit app
├── pipeline/         # ML pipeline
├── tests/            # Unit tests
└── results/          # Saved outputs
```

## 🎨 Dashboard Features

Interactive visualization with 6 pages:
1. **Overview** - Key findings and metrics
2. **Model Comparison** - Performance tables and charts
3. **Per-Class Metrics** - Heatmaps by class and crop
4. **Confusion Matrix** - Interactive 19×19 visualization
5. **Bootstrap Analysis** - Confidence intervals
6. **Cap Progression** - Data efficiency analysis

## 🔧 Configuration

Edit `pipeline/pipeline_config.yaml`:

```yaml
data:
  image_size: 128
  num_classes: 19

training:
  seed: 22
  max_epochs: 30
  batch_size: 32

evaluation:
  bootstrap_draws: 1000
  recall_threshold: 0.70
```

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=src
```

## 📝 Citation

```bibtex
@misc{plantvillage2026,
  title={PlantVillage Leaf Disease Classifier with Leak-Free Protocol},
  author={Team 15},
  year={2026},
  publisher={GitHub},
  url={https://github.com/yourusername/plantvillage-classifier}
}
```

## 📄 License

MIT License - see [LICENSE](LICENSE) file.

## 🙏 Acknowledgments

- **PlantVillage Dataset**: Hughes & Salathé (2015)
- **MobileNetV2**: Sandler et al. (2018)
- **CBAM**: Woo et al. (2018)

---

**Note**: Academic research project. Field validation recommended before production use.
