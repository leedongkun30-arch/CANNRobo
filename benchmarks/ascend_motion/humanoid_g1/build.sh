set -eu
cd /workspace/h_opt
base=/usr/local/python3.12.14/lib/python3.12/site-packages
acl=/usr/local/Ascend/ascend-toolkit/latest
abi=$(python -c 'import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
for src in p6a_cpp_trajopt p6b_cpp_direct p7a_cpp_prm; do
 if [[ $src.so -nt $src.cpp ]]; then continue; fi
 g++ -O3 -shared -std=c++17 -fPIC -fvisibility=hidden -D_GLIBCXX_USE_CXX11_ABI=$abi -I/usr/local/python3.12.14/include/python3.12 -I$acl/include -I$acl/include/super_kernel -I$base/torch/include -I$base/torch/include/torch/csrc/api/include -I$base/torch_npu/include "$src.cpp" -L$base/torch/lib -L$base/torch_npu/lib -L$acl/lib64 -ltorch -ltorch_cpu -ltorch_python -lc10 -ltorch_npu -lascendcl -o "$src.so"
 echo BUILT $src
done
g++ -O3 -shared -std=c++17 -fPIC -I/usr/local/python3.12.14/include/python3.12 -I$base/torch/include geometry.cpp -o geometry_h2.so
echo BUILT geometry_h2
