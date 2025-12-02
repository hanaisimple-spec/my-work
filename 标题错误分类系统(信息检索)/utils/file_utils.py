import os

def ensure_directory(directory):
    """
    确保目录存在，不存在则创建。

    Args:
        directory (str): 目录路径。
    """
    if not os.path.exists(directory):
        os.makedirs(directory)

def get_file_list(directory, extension):
    """
    获取目录中所有指定扩展名的文件。

    Args:
        directory (str): 目录路径。
        extension (str): 文件扩展名。

    Returns:
        list: 文件路径列表。
    """
    return [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(extension)]