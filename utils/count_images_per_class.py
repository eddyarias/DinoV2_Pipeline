import os
import matplotlib.pyplot as plt

def is_image_file(filename):
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.PNG'}
    return any(filename.lower().endswith(ext) for ext in image_extensions)

def count_images_per_class(root_dir):
    class_counts = {}
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Ignorar el directorio 'outputs'
        if 'outputs' in dirpath.split(os.sep):
            continue
        image_count = sum(1 for f in filenames if is_image_file(f))
        if image_count > 0:
            rel_path = os.path.relpath(dirpath, root_dir)
            # Ignorar la palabra 'data' al inicio de la ruta
            if rel_path.startswith('data' + os.sep):
                rel_path = rel_path[len('data' + os.sep):]
            elif rel_path == 'data':
                rel_path = ''
            class_counts[rel_path] = image_count
    return class_counts

def save_bar_chart(class_counts, output_path):
    # Ordenar las clases alfabéticamente por nombre (eje x)
    sorted_items = sorted(class_counts.items(), key=lambda x: x[0])
    classes = [item[0] for item in sorted_items]
    counts = [item[1] for item in sorted_items]
    # Figura más ancha para acomodar etiquetas en x
    plt.figure(figsize=(16, 6))
    bars = plt.bar(classes, counts, color='C0')
    plt.xlabel('Clase')
    plt.ylabel('Cantidad de imágenes')
    plt.title('Cantidad de imágenes por clase (escala logarítmica)')
    # Usar escala logarítmica en el eje Y (cantidad)
    plt.yscale('log')
    # Rotar etiquetas de clases para que sean legibles
    plt.xticks(rotation=45, ha='right', fontsize=9)
    # Agregar los números encima de cada barra
    for bar, count in zip(bars, counts):
        h = bar.get_height()
        # colocar el texto un 5% por encima de la altura de la barra (funciona bien en escala log)
        y = h * 1.05 if h > 0 else 0.1
        plt.text(bar.get_x() + bar.get_width() / 2, y, f'{count}', ha='center', va='bottom', fontsize=9)

    # Mostrar cuántas clases hay en el gráfico (esquina superior derecha)
    try:
        n_classes = len(classes)
    except Exception:
        n_classes = 0
    plt.gca().annotate(f'Clases: {n_classes}', xy=(0.98, 0.98), xycoords='axes fraction',
                       ha='right', va='top', fontsize=10,
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

if __name__ == "__main__":
    current_dir = "../../Datasets/data_clasificadorTipoLadoDocumento/data_augmented/"
    counts = count_images_per_class(current_dir)
    for class_name, count in counts.items():
        print(f"{class_name}: {count} imágenes")
    save_bar_chart(counts, 'cantidad_imagenes_por_clase.png')