# Standalone Julia benchmark: full sparse RHS, warm then repeat serially.
using LinearAlgebra
include(joinpath(ARGS[1],"coupled_cart.jl"))
function cpu_seconds()
    handle=ccall((:GetCurrentProcess,"kernel32"),Ptr{Cvoid},())
    c,e,k,u=Ref{UInt64}(),Ref{UInt64}(),Ref{UInt64}(),Ref{UInt64}()
    ok=ccall((:GetProcessTimes,"kernel32"),Int32,
        (Ptr{Cvoid},Ref{UInt64},Ref{UInt64},Ref{UInt64},Ref{UInt64}),
            handle,c,e,k,u)
    ok!=0 || error("CPU timer unavailable")
    return (k[]+u[])*1e-7
end
function run(path,out,reps,jacobian)
    data=open(path) do io
        model=read(io,Int32);
        n,np,width=(read(io,Int32) for i in 1:3)
        f=read!(io,Matrix{Float64}(undef,n,4))
        z,a,p=(read!(io,Vector{Float64}(undef,i)) for i in (5,5,np))
        return model,f,z,a,p
    end
    model,f,z,a,p=data
    seeds=jacobian ? [(i,1.) for i in 1:42] : ()
    simulate(ff)=model==0 ? SparseCaRT.simulate_cart(ff,z,a,p;jacobian=
        jacobian,solver=:rk2_ar,rtol=.001,atol=
        .001) : SparseCaRT.simulate_cartplus(ff,z,a,p;seeds=seeds,solver=
        :rk2_ar,rtol=.001,atol=.001)
    simulate(f[1:8,:]);
    cpu=zeros(reps);
    wall=zeros(reps);
    result=nothing
    for k in 1:reps
        GC.gc();
        c=cpu_seconds();
        t=time_ns();
        result=simulate(f)
        cpu[k]=cpu_seconds()-c;
        wall[k]=(time_ns()-t)/1e9
    end
    open(out,"w") do io
        write(io,wall,cpu,result.q)
        if jacobian
            write(io,result.jacobian)
        end
    end
end
BLAS.set_num_threads(1)
run(ARGS[2],ARGS[3],parse(Int,ARGS[4]),length(ARGS)<5 || ARGS[5]!="q")
