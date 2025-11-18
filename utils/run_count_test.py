import tempfile
import os
from utils.count_images_per_class import count_images_per_class, save_bar_chart

def make_tmp_dataset(base_dir=None):
    base = base_dir or tempfile.mkdtemp(prefix='test_counts_')
    classes = ['factura', 'recibo', 'contrato_largo_nombre']
    counts = [3, 1, 5]
    for c, n in zip(classes, counts):
        d = os.path.join(base, c)
        os.makedirs(d, exist_ok=True)
        for i in range(n):
            # crear archivos vacíos con extensión de imagen
            open(os.path.join(d, f'image_{i}.jpg'), 'a').close()
    return base

if __name__ == '__main__':
    base = make_tmp_dataset()
    print('Directorio temporal creado en:', base)
    counts = count_images_per_class(base)
    print('Conteos:', counts)
    out_path = os.path.join(os.getcwd(), 'tmp_count_chart.png')
    save_bar_chart(counts, out_path)
    print('Gráfica guardada en:', out_path)
