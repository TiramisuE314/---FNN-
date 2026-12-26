import numpy as np
from pathlib import Path
import re

data_type_table = {
    0x08: np.dtype("u1"),
    0x09: np.dtype("i1"),
    0x0B: np.dtype(">i2"),
    0x0C: np.dtype(">i4"),
    0x0D: np.dtype(">f4"),
    0x0E: np.dtype(">f8"),
}

#读取二进制数据
buffers={}
directory=Path.cwd()
mnist_dir = directory / "MINST"
for file_path in mnist_dir.iterdir():
    if file_path.is_file():
        with open(file_path,'rb') as f:
            data_type_raw=int.from_bytes(f.read(3), byteorder="big")
            data_type=data_type_table[data_type_raw]

            d_num = int.from_bytes(f.read(1), byteorder="big")
            shape = tuple(
                int.from_bytes(f.read(4), byteorder="big")
                for i in range(d_num)
            )
            data=f.read()
            buffer={
                "data_type":data_type,
                "d_num":d_num,
                "shape":shape,
                "data":data
            }
            buffers[file_path.name]=buffer
"""
import struct

magic_number = f.read(4)
zero, data_type, d_num = struct.unpack(">HBB", magic_number)
shape = struct.unpack(">" + "I" * d_num, f.read(4 * d_num))
"""
for key in buffers.keys():
    buffer=buffers[key]["data"]
    dtype=buffers[key]["data_type"]
    shape=buffers[key]["shape"]
    if len(buffer) == np.prod(shape) * dtype.itemsize:
        data_raw=np.frombuffer(buffer=buffer,dtype=dtype)
        data=np.reshape(data_raw,shape=shape)
        
        name=re.sub(r"\.", "-", key)+"-processed"
        np.save(name,data)
    else:
        raise ValueError(f"{key}: payload size does not match shape and dtype")