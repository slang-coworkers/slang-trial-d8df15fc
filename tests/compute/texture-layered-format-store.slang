// A formatted (`[format]`) store on a CUDA layered texture must reach the PTX. On CUDA a
// converting write lowers to `surf<ND>Layeredwrite_convert`, and the 1D/2D layered variants
// perform the store with `sust.p.a1d` / `sust.p.a2d` inline PTX. An empty helper body drops
// the store silently: compilation succeeds and the kernel body emits nothing. `rgba8` backing
// with a `float4` element type forces the converting path.

//TEST:SIMPLE(filecheck=CUDA): -target cuda -entry computeMain -stage compute
//TEST:SIMPLE(filecheck=PTX): -target ptx -entry computeMain -stage compute
//TEST:SIMPLE(filecheck=NEG): -target cuda -entry computeMain -stage compute

// The stores go through the converting layered helpers, coordinate-unscaled (`* 1`) because
// the helper packs the format itself.
//CUDA: surf1DLayeredwrite_convert<{{.*}}>({{.*}}, {{.*}}.x * 1, {{.*}}.y,
//CUDA: surf2DLayeredwrite_convert<{{.*}}>({{.*}}, {{.*}}.x * 1, {{.*}}.y, {{.*}}.z,

// The PTX must carry the formatted layered stores themselves.
//PTX-DAG: sust.p.a1d.v4.b32.zero
//PTX-DAG: sust.p.a2d.v4.b32.zero

// The plain layered calls must not appear at an access site: they would skip the format
// conversion. The trailing `<` matches only a call site, never a prelude declaration.
//NEG: computeMain
//NEG-NOT: surf1DLayeredwrite<
//NEG-NOT: surf2DLayeredwrite<

[format("rgba8")]
RWTexture1DArray<float4> outputArray1D;

[format("rgba8")]
RWTexture2DArray<float4> outputArray2D;

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain()
{
    outputArray1D[uint2(0, 1)] = float4(0.25, 0.5, 0.75, 1.0);
    outputArray2D[uint3(0, 0, 1)] = float4(0.25, 0.5, 0.75, 1.0);
}
