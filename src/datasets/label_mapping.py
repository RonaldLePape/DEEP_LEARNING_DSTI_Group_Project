import os


def create_label_mapping(data_root):
    """Generate label2id and id2label mappings from dataset directory"""
    classes = sorted([d for d in os.listdir(data_root) 
                     if os.path.isdir(os.path.join(data_root, d))])
    label2id = {name: i for i, name in enumerate(classes)}
    id2label = {i: name for name, i in label2id.items()}
    return label2id, id2label