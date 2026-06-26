import requests
import os
from pathlib import Path

def download_cpc_scheme(save_path=None):
    """
    下载USPTO CPC方案Y02A的PDF文件
    
    Args:
        save_path (str, optional): 保存文件的路径。如果为None，则保存到当前目录
        
    Returns:
        str: 保存的文件路径
    """
    url = "https://www.uspto.gov/web/patents/classification/cpc/pdf/cpc-scheme-Y02A.pdf"
    
    # 如果未指定保存路径，使用当前目录下的原文件名
    if save_path is None:
        save_path = Path.cwd() / "cpc-scheme-Y02A.pdf"
    else:
        save_path = Path(save_path)
        # 如果指定的是目录，则在目录下使用原文件名
        if save_path.is_dir():
            save_path = save_path / "cpc-scheme-Y02A.pdf"
    
    try:
        print(f"正在从 {url} 下载文件...")
        
        # 发送GET请求，允许重定向，设置超时
        response = requests.get(url, allow_redirects=True, timeout=30)
        response.raise_for_status()  # 检查请求是否成功
        
        # 检查内容类型，确保是PDF
        content_type = response.headers.get('content-type', '')
        if 'application/pdf' not in content_type:
            print(f"警告: 响应内容类型为 {content_type}，可能不是PDF文件")
        
        # 创建目录（如果不存在）
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 写入文件
        with open(save_path, 'wb') as file:
            file.write(response.content)
        
        # 获取文件大小
        file_size = save_path.stat().st_size
        print(f"文件已成功下载: {save_path}")
        print(f"文件大小: {file_size:,} 字节 ({file_size / 1024:.2f} KB)")
        
        return str(save_path)
        
    except requests.exceptions.RequestException as e:
        print(f"下载失败: {e}")
        raise
    except Exception as e:
        print(f"保存文件时出错: {e}")
        raise


# 使用示例
if __name__ == "__main__":
    # 示例1: 下载到当前目录
    download_cpc_scheme()
    
    # 示例2: 下载到指定目录
    # download_cpc_scheme("/path/to/your/download/folder/")
    
    # 示例3: 下载并指定完整文件名
    # download_cpc_scheme("/custom/path/my_cpc_file.pdf")