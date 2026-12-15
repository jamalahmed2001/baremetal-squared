// Synthetic min/max readback fixture. Distinct 16-bit values expose channel or byte swaps.
RWTexture2D<uint2> dst : register(u0);
[RootSignature("DescriptorTable(UAV(u0))")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst[id.xy] = uint2(0x1234u + id.x, 0xAB00u + id.y);
}
