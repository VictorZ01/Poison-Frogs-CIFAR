import numpy as np
import pickle
import os 
from pathlib import Path 

def load_cifer_batch(file_path):
    with open()(file_path, 'rb') as f:
        dict = pickle.load(f, encoding='bytes')
    return dict[b'data'], dict[b'labels'],dict[b'label_names']

def prepare_dataset(
        cifar_file_path,
        selected_classes=[0,1,2,3],
        target_class= 5,
        base_class = 3,
        images_per_class = 300,
        num_targets = 10,
        num_bases=10,
        seed= 42
):
    np.random.seed(seed)
    all_images = []
    all_labels = []

    for i in range(0,6):
        batch_file = os.path.join(cifar_file_path, f'data_batch_{i}')
        images, labels, label_names = load_cifer_batch(batch_file)
        all_images.append(images)

    all_images= np.vstack(all_images)
    all_labels = np.array(all_labels)
    mask = np.isin(all_labels, selected_classes)
    filtered_images = all_images[mask]
    filtered_labels = all_labels[mask]

    train_images = []
    train_labels = []

    for selected_class in selected_classes:
        selected_mask = filtered_labels == selected_class
        selected_images = filtered_images[selected_mask]
        selected_labels = filtered_labels[selected_mask]

        indices = np.random.choice(len(selected_images),min(images_per_class, len(selected_images)),replace=False)
        train_images.append(selected_images[indices])
        train_labels.append(selected_labels[indices])

    train_images = np.vstack(train_images)
    train_labels = np.hstack(train_labels)

    target_mask = train_labels == target_class
    target_indices = np.where(target_mask)[0]

    selected_target_indices = np.random.choice(target_indices, num_targets, replace=False)
    target_images = train_images[selected_target_indices]
    target_labels = train_labels[selected_target_indices]

    train_mask = np.ones(len(train_images), dtype=bool)
    train_mask[selected_target_indices] = False
    train_images = train_images[train_mask]
    train_labels = train_labels[train_mask]

    base_mask = train_labels == base_class
    base_indices = np.where(base_mask)[0]

    selected_base_indices = np.random.choice(base_indices, num_bases, replace=False)
    base_imges = train_images[selected_base_indices]
    base_labels = train_labels[selected_base_indices]

    output_dir = Path('prepared_data')
    output_dir.mkdir(exist_ok=True)
    
    np.save(output_dir / 'train_images.npy', train_images)
    np.save(output_dir / 'train_labels.npy', train_labels)
    np.save(output_dir / 'target_images.npy', target_images)
    np.save(output_dir / 'target_labels.npy', target_labels)
    np.save(output_dir / 'base_images.npy', base_imges)
    np.save(output_dir / 'base_labels.npy', base_labels)
    return {
        'train_images': train_images,
        'train_labels': train_labels,
        'target_images': target_images,
        'target_labels': target_labels,
        'base_images': base_imges,
        'base_labels': base_labels
    }

if __name__ == '__main__':
    data = prepare_dataset(
        selected_classes=[0, 1, 2, 3],  
        target_class=0, 
        base_class=1,   
        images_per_class=300,
        num_targets=10,
        num_bases=10
    )