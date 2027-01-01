# Read raw fixture; time only model work and calibration-coordinate
# conversion.
using LinearAlgebra, Statistics
include("cart_sequential.jl")
BLAS.set_num_threads(1)
function main(folder,smoke)
    for path in sort(readdir(folder;join=true))
        endswith(path,".input") || continue
        f,z,a,p,seed,joint=open(path) do io
            n,np,j=read(io,Int32),read(io,Int32),read(io,Int32)
            f=read!(io,Matrix{Float64}(undef,n,4))
            z,a,p,seed=(read!(io,Vector{Float64}(undef,k)) for k in (5,5,
                np,np))
            f,z,a,p,seed,j!=0
        end
        dest=replace(path,r"\.input$"=>smoke ? ".smoke" : ".output")
        isfile(dest) && continue
        try
            run(ff)=begin
                q,j=SequentialCaRT.simulate(ff,z,a,p,joint)
                q,joint ? j.*transpose(seed) : j
            end
            run(f[1:8,:])
            samples=Float64[];
            q=Float64[];
            j=zeros(0,0)
            for k=1:(smoke ? 1 : 3)
                push!(samples,@elapsed (q,j)=run(smoke ? f[1:30,:] : f))
                println(basename(path)," rep ",k," ",samples[end]);
                flush(stdout)
            end
            open(dest,"w") do io;
            write(io,samples,q,j);
            end
        catch err
            open(dest*".error","w") do io;
            showerror(io,err,catch_backtrace());
            end
            showerror(stdout,err,catch_backtrace());
            println();
            flush(stdout)
        end
    end
end
main(ARGS[1],length(ARGS)>1 && ARGS[2]=="smoke")
