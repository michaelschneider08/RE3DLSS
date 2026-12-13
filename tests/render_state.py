"""Run extracted render-state logic with a mock GPU. Requires a C++17 compiler."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1] / 'src'
api = (root / 'rdx/rdx_api.cpp').read_text()
ray = (root / 'redstone.inl').read_text()
draw = api[api.index('void CommandList::draw('):api.index('void CommandList::draw_indexed(')]
extent = ray[ray.index('unsigned RayExtent('):ray.index('void DestroySignal(')]
reset = ray[ray.index('    if (rayResetPending)'):ray.index('    if (!g_set.redstone)')]
source = """
#include <cassert>
#include <cstdint>
#include <string>
struct {bool fastRays=true;} g_set;
struct {uint64_t last=4,captured=4;int latest=1;std::string status;} rays,giRays;
bool rayResetPending;
int resets=0,g_replaced=4;
namespace fsr {void ResetRayContexts(){++resets;}}
void Log(const char*,...){}
struct Mock {
    int topology=4;
    void DrawInstanced(int,int,int,int){assert(topology==4);}
    void IASetPrimitiveTopology(int t){topology=t;}
};
struct CommandList {
    Mock* l_;
    struct {bool restoreTopology=true; int gameTopology=5;} act;
    void draw(uint32_t,uint32_t,uint32_t,uint32_t);
};
""" + draw + extent + "void process(){\n" + reset + """
}
int main(){
    Mock gpu;
    CommandList list{&gpu};
    list.draw(3,1,0,0);
    assert(gpu.topology==5 && !list.act.restoreTopology);
    assert(RayExtent(1920)==960 && RayExtent(1080)==540);
    assert(RayExtent(1707)==854 && RayExtent(320)==320);
    g_set.fastRays=false;
    assert(RayExtent(1920)==1920);
    for(int i=1;i<=100;i++){
        rayResetPending=true;
        process();
        process();
        assert(resets==i && !rayResetPending);
        for(auto* r : {&giRays,&rays}){
            assert(r->latest==-1 && r->last==~0ull && r->captured==~0ull);
            r->last=r->captured=++g_replaced;
            r->latest=0;
        }
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / 'test'
    subprocess.run(['c++','-std=c++17','-x','c++','-','-o',exe],input=source,text=True,check=True)
    subprocess.run([exe],check=True)
print('Mock UI topology restoration, ray dimensions and 100 reset cycles passed')
