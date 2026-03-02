# Preference-Based Learning for Diffusion Policies

Master's thesis investigating whether diffusion-based manipulation policies can be improved through preference-based learning by reweighting probability mass within their learned action distribution.

## Abstract

Diffusion-based policies have emerged as powerful approaches for robotic manipulation, capable of representing multimodal action distributions and generating temporally coherent behaviors. This thesis investigates whether such policies can be improved through preference-based learning extracted from their own stochastic rollouts.

**Key Finding:** Preference-based updates consistently degrade rather than improve performance, revealing fundamental challenges in data quality, temporal credit assignment, and distributional compatibility.

## Repository Contents

- **Simulation Environment:** MuJoCo-based tomato harvesting task
- **Replay Protocol:** State reconstruction and preference pair extraction
- **Training Code:** Flow-matching baseline + preference-based updates
- **Evaluation:** Benchmark protocols and analysis scripts

## Requirements

- Python 3.10+
- PyTorch 2.0+
- MuJoCo 3.4.0
- Additional dependencies in `requirements.txt`

## Installation
```bash
git clone https://github.com/yourusername/preference-diffusion-policies.git
cd preference-diffusion-policies
pip install -r requirements.txt
```

## Results

Training on combined demonstration and preference data (72% demonstrations, 28% preference pairs) **degrades** success from 76.7% to 66.0%. Preference-based updates provide no improvement over standard fine-tuning.

See thesis document for full analysis.

## License

MIT