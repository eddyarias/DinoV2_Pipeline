python generate_tsne.py --checkpoint resultados/outputs_dinov2_siamese_1/best_model_0.19loss.pth --device cuda --batch-size 32 --max-samples 6200


pip uninstall -y torch torchvision torchaudio xformers triton
pip install torch==2.2.2+cu121 torchvision==0.17.2+cu121 torchaudio==2.2.2+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
pip install xformers==0.0.25.post1 --extra-index-url https://download.pytorch.org/whl/cu121

python train_clasificator.py