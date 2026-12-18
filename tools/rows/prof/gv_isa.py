import re,subprocess,sys,collections
L='/opt/rocm/llvm/bin/'; so=sys.argv[1]; d=sys.argv[2]
subprocess.run([L+'llvm-objcopy','--dump-section','.hip_fatbin='+d+'/fatbin.bin',so,'/dev/null'],check=True)
subprocess.run([L+'clang-offload-bundler','--unbundle','--type=o','--targets=hipv4-amdgcn-amd-amdhsa--gfx1201','--input='+d+'/fatbin.bin','--output='+d+'/co.elf'],check=True)
dis=subprocess.run([L+'llvm-objdump','-d','--mcpu=gfx1201',d+'/co.elf'],capture_output=True,text=True).stdout
counts={};name=None
for line in dis.splitlines():
    m=re.match(r'^[0-9a-f]+ <(.+)>:$',line)
    if m: name=m.group(1); counts[name]=collections.Counter(); continue
    if not name: continue
    p=line.split()
    if not p or not re.match(r'^[a-z][a-z_0-9]*$',p[0]): continue
    counts[name][p[0]]+=1
dem=subprocess.run([L+'llvm-cxxfilt'],input='\n'.join(counts),capture_output=True,text=True).stdout.split('\n')
for n,dn in zip(counts,dem):
    if 'gg_gemv_kernel<' not in dn or 'true' in dn.split(',')[2]: continue
    if not re.search(sys.argv[3], dn): continue
    c=counts[n]; tot=sum(c.values())
    top=[(k,v) for k,v in c.most_common(14)]
    dual=sum(v for k,v in c.items() if k.startswith('v_dual')); pk=sum(v for k,v in c.items() if k.startswith('v_pk_'))
    print(dn[:90], 'total',tot,'v_dual',dual,'v_pk',pk)
    print('   ',top)
