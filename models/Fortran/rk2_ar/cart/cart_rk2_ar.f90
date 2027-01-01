! ========================================================================
! SAGEhydrology | Fortran model source
! File: Fortran/rk2_ar/cart/cart_rk2_ar.f90
!
! Independent model equations, analytic tangents and numerical support.
!
! SAGE adaptations: Jasper A. Vrugt, University of California, Irvine.
! Upstream model: Xia (2026). See the native model license notices.
! ========================================================================

module dual_math
 use iso_fortran_env, only: real64,int64
 implicit none
 integer, parameter :: dp=real64, L=NLANE
 type :: dual
   real(dp) :: v=0._dp
   integer(int64)::mask=0
   real(dp),allocatable::d(:)
 end type
 interface operator(+)
   module procedure add
 end interface
 interface operator(-)
   module procedure sub,neg
 end interface
 interface operator(*)
   module procedure mul
 end interface
 interface operator(/)
   module procedure div
 end interface
 contains
 ! Return a native derivative from a compact, dependency-indexed array.
 ! INPUT: x (dual), k (one-based native index). OUTPUT: scalar derivative.
 elemental function getd(x,k) result(v)
 type(dual),intent(in)::x
 integer,intent(in)::k
 real(dp)::v
 v=0
 if(btest(x%mask,k-1))v=x%d(popcnt(iand(x%mask, &
     ishft(1_int64,k-1)-1_int64))+1)
 end function

 ! Seed a single native derivative. No dense derivative array is formed.
 elemental function seed(v,k,d) result(x)
 real(dp),intent(in)::v,d
 integer,intent(in)::k
 type(dual)::x
 x%v=v
#ifdef PRIMAL_ONLY
 x%mask=0
 allocate(x%d(0))
#else
 x%mask=ibset(0_int64,k-1)
 allocate(x%d(1))
 x%d(1)=d
#endif
 end function

 ! Derivative support union and analytic scalar operation.
 ! INPUT: x,y (dual operands); v (primal result); op (operation code).
 ! OUTPUT: z (compact dual with exactly the union of both supports).
 pure function merge_dual(x,y,v,op) result(z)
 type(dual),intent(in)::x,y
 real(dp),intent(in)::v
 integer,intent(in)::op
 type(dual)::z
 integer(int64)::todo
 integer::k,i
 real(dp)::a,b
 z%v=v
 z%mask=ior(x%mask,y%mask)
 allocate(z%d(popcnt(z%mask)))
 todo=z%mask
 i=0
 do while(todo/=0)
   k=trailz(todo)+1
   i=i+1
   a=getd(x,k)
   b=getd(y,k)
   select case(op)
   case(1)
     z%d(i)=a+b
   case(2)
     z%d(i)=a-b
   case(3)
     z%d(i)=a*y%v+b*x%v
   case(4)
     z%d(i)=(a-v*b)/y%v
   end select
   todo=ibclr(todo,k-1)
 enddo
 end function

 ! Scale derivatives analytically; retain their complete structural support.
 elemental function chain(v,x,a) result(z)
 real(dp),intent(in)::v,a
 type(dual),intent(in)::x
 type(dual)::z
 z%v=v
 z%mask=x%mask
 z%d=a*x%d
 end function

 ! Extract only selected routing lanes, in increasing native order.
 pure function extract(x,keys) result(d)
 type(dual),intent(in)::x
 integer,intent(in)::keys(:)
 real(dp)::d(size(keys))
 integer::i
 do i=1,size(keys)
   d(i)=getd(x,keys(i))
 enddo
 end function

 ! Assign a compact static routing support to a scalar.
 pure function pack_dual(v,keys,d) result(x)
 real(dp),intent(in)::v,d(:)
 integer,intent(in)::keys(:)
 type(dual)::x
 integer::i
 x%v=v
 do i=1,size(keys)
   x%mask=ibset(x%mask,keys(i)-1)
 enddo
 x%d=d
 end function

 ! Compare candidate error over the structural union only; the original
 ! dense denominator remains in the caller.
 pure subroutine accumulate_error(x,y,rtol,atol,squared)
 type(dual),intent(in)::x,y
 real(dp),intent(in)::rtol,atol
 real(dp),intent(inout)::squared
 integer(int64)::todo
 integer::k
 real(dp)::a,b,r
 todo=ior(x%mask,y%mask)
 do while(todo/=0)
   k=trailz(todo)+1
   a=getd(x,k)
   b=getd(y,k)
   r=(a-b)/(atol+rtol*abs(a))
   squared=squared+r*r
   todo=ibclr(todo,k-1)
 enddo
 end subroutine

 ! Construct a constant dual number with zero derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! v : Primal numerical value or incoming depth series.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Dual constant.
 elemental function c(v) result(x)
 real(dp),intent(in)::v
 type(dual)::x
 x%v=v
 allocate(x%d(0))
 end function
 ! Add values and their forward derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Sum with propagated derivatives.
 elemental function add(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z%v=x%v+y%v
 z=merge_dual(x,y,z%v,1)
 end function
 ! Subtract values and their forward derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Difference with propagated derivatives.
 elemental function sub(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z%v=x%v-y%v
 z=merge_dual(x,y,z%v,2)
 end function
 ! Negate a dual number and its derivatives.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Negated dual scalar.
 elemental function neg(x) result(z)
 type(dual),intent(in)::x
 type(dual)::z
 z%v=-x%v
 z=chain(z%v,x,-1._dp)
 end function
 ! Multiply values using the product rule.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Product with propagated derivatives.
 elemental function mul(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z%v=x%v*y%v
 z=merge_dual(x,y,z%v,3)
 end function
 ! Divide values using the quotient rule.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Quotient with propagated derivatives.
 elemental function div(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z%v=x%v/y%v
 z=merge_dual(x,y,z%v,4)
 end function
 ! Evaluate the exponential and its analytic derivative.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Dual exponential.
 elemental function ex(x) result(z)
 type(dual),intent(in)::x
 type(dual)::z
 z%v=exp(x%v)
 z=chain(z%v,x,z%v)
 end function
 ! Raise a positive base to a power and propagate derivatives.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! k : Power exponent or stage count.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Power and its forward derivatives.
 elemental function pw(x,k) result(z)
 type(dual),intent(in)::x
 real(dp),intent(in)::k
 type(dual)::z
 z%v=x%v**k
 z=chain(z%v,x,k*x%v**(k-1))
 end function
 ! Select the smaller primal value and its derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Selected dual scalar.
 elemental function lo(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z=x
 if(x%v>y%v)z=y
 end function
 ! Select the larger primal value and its derivative lanes.
 !
 ! INPUT ARGUMENTS:
 ! x : Input numerical value, possibly a forward derivative scalar.
 ! y : Second numerical operand or state vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Function result: Selected dual scalar.
 elemental function hi(x,y) result(z)
 type(dual),intent(in)::x,y
 type(dual)::z
 z=x
 if(x%v<y%v)z=y
 end function
end module
module cart10_model
 use dual_math
 use, intrinsic :: ieee_arithmetic
 implicit none
 integer,parameter::m=16,ns=8+3*m
 include 'dop853.inc'
 contains
 ! Simulate the selected CaRT formulation and optional sensitivities.
 !
 ! INPUT ARGUMENTS:
 ! f : N-by-4 daily forcing [P, T, PET, training]; mm, deg C, mm, 0/1.
 ! z : Five elevation-band heights (m).
 ! area : Five nonnegative elevation-band area fractions, summing to one.
 ! p : Ten CaRT encoded coordinates or 42 packed CaRT+ coefficients.
 ! rtol : Positive relative integration error tolerance.
 ! atol : Positive absolute integration error tolerance.
 ! out : Output buffer containing the computed depth or dual value series.
 !
 ! OUTPUT ARGUMENTS:
 ! out : N dual discharge values (mm/day); derivatives occupy compile-time
 !   NLANE lanes.
 subroutine simulate(f,z,area,p,rtol,atol,out)
 real(dp),intent(in)::f(:,:),z(5),area(5),p(10),rtol,atol
 type(dual),intent(out)::out(size(f,1))
 type(dual)::par(10),cap,x3,tau,kp,cf,gamma,rate,gbar
 type(dual)::warm(5),sf(5),potential(5),snow(5),net,demand,atm,pet
 real(dp)::offset(5),eta9(m),eta1(2*m),h0(2*m),h1(0:2*m),tt,rain
 real(dp)::next_h
 logical::active(5),cold(5),pilot
 integer::i,b0,n
 n=size(f,1)
 par=c(p)
 do i=1,L
   par(i)=seed(p(i),i,1._dp)
 enddo
 cap=ex(par(1))
 x3=ex(par(3))
 tau=ex(par(4))
 kp=c((4._dp/9)**4)*ex(par(6))
 cf=ex(par(8))
 gamma=ex(par(10))
 rate=c(real(m,dp))/par(2)
 offset=(z-dot_product(area,z))/1000
 do i=0,m
   h1(i)=(real(i,dp)/m)**2.5_dp
 enddo
 h0(:m)=h1(1:m)-h1(0:m-1)
 do i=1,m
   eta9(i)=h0(i)/sum(h0(i:m))
 enddo
 do i=0,2*m
   tt=real(i,dp)/m
   if(tt<=1)then
      h1(i)=.5_dp*tt**2.5_dp
   else
      h1(i)=1-.5_dp*(2-tt)**2.5_dp
   endif
 enddo
 h0=h1(1:)-h1(:2*m-1)
 do i=1,2*m
   eta1(i)=h0(i)/sum(h0(i:))
 enddo
 gbar=c(0._dp)
 pilot=.true.
 call run_pass()
 gbar=hi(gbar/c(real(max(1,count(f(:,4)==1._dp)),dp)),c(1.e-6_dp))
 pilot=.false.
 call run_pass()
 contains
 ! Run the pilot recharge pass or the full discharge integration.
 !
 ! INPUT ARGUMENTS:
 ! None; uses enclosing model state and forcing.
 !
 ! OUTPUT ARGUMENTS:
 ! Updates captured recharge reference or output discharge series.
 subroutine run_pass()
 type(dual),allocatable::y(:),prev(:),before(:),after(:)
 real(dp)::hits(5),now,dt
 type(dual)::event
 integer::lim,Nstate,j,band
 Nstate=ns+5
 lim=n
 if(pilot)then
   Nstate=7
   lim=0
   do j=1,n
     if(f(j,4)==1)lim=j
   enddo
 endif
 next_h=.001_dp
 allocate(y(Nstate),prev(Nstate),before(Nstate),after(Nstate))
 y=c(0._dp)
 y(6)=c(.7_dp)*cap
 if(.not.pilot)then
   y(7)=c(.5_dp)*x3
   y(8)=gbar*tau
 endif
 do j=1,lim
   rain=f(j,1)
   pet=c(f(j,3))
   warm=c(f(j,2))-c(offset)*gamma-par(7)
   do band=1,5
     cold(band)=warm(band)%v<0
     sf(band)=c(0._dp)
     if(cold(band))sf(band)=par(9)*c(rain)
     potential(band)=hi(warm(band),c(0._dp))*cf
     active(band)=y(band)%v>0.or.sf(band)%v-potential(band)%v>0
   enddo
   now=0
   prev=y
   do while(now<1)
     call forcing()
     hits=huge(1._dp)
     do band=1,5
       if(active(band).and.snow(band)%v<0)hits(band)=max(0._dp, &
     & y(band)%v)/(-snow(band)%v)
     enddo
     dt=min(1-now,minval(hits))
     if(dt>0)call integrate(y,dt)
     now=now+dt
     do band=1,5
       if(hits(band)>dt)cycle
       if(L>0)then
         call forcing()
         call rates(y,before)
         event=chain(0._dp,y(band),-1/before(band)%v)
       endif
       active(band)=.false.
       y(band)=c(0._dp)
       if(L>0)then
         call forcing()
         call rates(y,after)
         do b0=1,Nstate
           if(before(b0)%v/=after(b0)%v) &
             y(b0)=y(b0)+c(before(b0)%v-after(b0)%v)*event
         enddo
         y(band)=c(0._dp)
       endif
     enddo
     if(1-now<1.e-14_dp)now=1
   enddo
   if(pilot)then
     if(f(j,4)==1)gbar=gbar+y(7)-prev(7)
   else
     out(j)=y(ns+1)-prev(ns+1)
   endif
 enddo
 end subroutine
 ! Assemble the interval forcing and active snow-store input.
 !
 ! INPUT ARGUMENTS:
 ! None; uses enclosing model state and forcing.
 !
 ! OUTPUT ARGUMENTS:
 ! Forcing terms used by the hydrologic rate evaluation.
 subroutine forcing()
 type(dual)::melt(5),liquid,e0
 integer::band
 liquid=c(0._dp)
 do band=1,5
   melt(band)=potential(band)
   if(.not.active(band))melt(band)=lo(melt(band),hi(sf(band),c(0._dp)))
   snow(band)=sf(band)-melt(band)
   liquid=liquid+c(area(band))*(c(merge(0._dp,rain,cold(band)))+melt(band))
 enddo
 e0=lo(liquid,pet)
 net=liquid-e0
 demand=pet-e0
 atm=e0
 end subroutine
 ! Evaluate hydrologic state derivatives for the current forcing.
 !
 ! INPUT ARGUMENTS:
 ! y : Second numerical operand or state vector.
 ! dy : Output state-derivative vector.
 !
 ! OUTPUT ARGUMENTS:
 ! Augmented state-rate vector (including cumulative fluxes).
 subroutine rates(y,dy,collectors,inlets)
 type(dual),optional,intent(in)::collectors(2)
 type(dual),optional,intent(out)::inlets(2)
 type(dual),intent(in)::y(:)
 type(dual),intent(out)::dy(size(y))
 type(dual)::soil,s,s2,infil,evap,recharge,direct,u9,u1,r,w,rr,loss,qr,qb,qg
 dy=c(0._dp)
 dy(1:5)=snow
 soil=y(6)
 s=soil/cap
 s2=s*s
 infil=(c(1._dp)-s2)*net
 evap=s*(c(2._dp)-s)*demand
 recharge=c(.25_dp)*kp*soil*s2*s2
 dy(6)=infil-evap-recharge
 if(pilot)then
   dy(7)=recharge
   return
 endif
 direct=net-infil
 if(present(inlets))inlets=[c(.9_dp)*direct,c(.1_dp)*direct]
 if(present(collectors))then
   u9=collectors(1)
   u1=collectors(2)
   dy(9:ns)=c(0._dp)
 else
 call cascade(y(9:8+m),c(.9_dp)*direct,eta9,dy(9:8+m),u9)
 call cascade(y(9+m:ns),c(.1_dp)*direct,eta1,dy(9+m:ns),u1)
 endif
 r=hi(y(7),c(0._dp))
 w=hi(y(8),c(0._dp))
 rr=r/x3
 loss=-par(5)*pw(rr,3.5_dp)
 qr=c(.25_dp)*r*pw(rr,4._dp)
 qb=hi(u1-c(.1_dp)*loss,c(0._dp))
 qg=w*w/(gbar*tau*tau)
 dy(7)=u9-qr-c(.9_dp)*loss
 dy(8)=recharge-qg
 dy(ns+1)=qr+qb+qg
 dy(ns+2)=atm+evap
 dy(ns+3)=c(.9_dp)*loss+lo(u1,c(.1_dp)*loss)
 dy(ns+4)=c(rain)+(par(9)-c(1._dp))*c(rain*sum(area,mask=cold))
 dy(ns+5)=recharge
 end subroutine
 ! Transfer storage through a sequence of linear routing stages.
 !
 ! INPUT ARGUMENTS:
 ! y : Second numerical operand or state vector.
 ! in : Inflow entering the first cascade stage.
 ! eta : Routing-stage exit fractions.
 ! dy : Output state-derivative vector.
 ! outflow : Collector flow leaving the cascade.
 !
 ! OUTPUT ARGUMENTS:
 ! Stage derivatives and total branch collector flow.
 subroutine cascade(y,in,eta,dy,outflow)
 type(dual),intent(in)::y(:),in
 real(dp),intent(in)::eta(:)
 type(dual),intent(out)::dy(size(y)),outflow
 type(dual)::release(size(y))
 integer::j
 release=y*rate
 dy(1)=in-release(1)
 outflow=c(0._dp)
 do j=1,size(y)
   if(j>1)dy(j)=c(1-eta(j-1))*release(j-1)-release(j)
   outflow=outflow+c(eta(j))*release(j)
 enddo
 end subroutine
 ! Integrate augmented states with embedded DOP853 error control.
 !
 ! INPUT ARGUMENTS:
 ! y : Second numerical operand or state vector.
 ! dt : Integration interval duration (days).
 !
 ! OUTPUT ARGUMENTS:
 ! Updated primal and derivative state at interval end.
 ! Advance a routing cascade exactly under constant and linear inflow.
 !
 ! INPUT ARGUMENTS:
 ! start : Initial stage stores and their native derivatives (mm).
 ! eta   : Fraction of release collected at each stage.
 ! left,right : Inflow at trial start and end (mm/day).
 ! h     : Trial duration (day), held fixed for sensitivities.
 !
 ! OUTPUT ARGUMENTS:
 ! euler,heun : Endpoint stores for constant and linear inflow.
 ! ue,uh : Interval-average collector fluxes (mm/day).
 subroutine route_pair(start,eta,left,right,h,euler,heun,ue,uh)
 type(dual),intent(in)::start(:),left,right
 real(dp),intent(in)::eta(:),h
 type(dual),intent(out)::euler(size(start)),heun(size(start)),ue,uh
 integer,parameter::nk=7,keys(nk)=[1, 2, 6, 7, 8, 9, 10]
 real(dp)::p0(0:size(start)),tail(0:size(start)),pa(size(start)), &
     aa(size(start)),bb(size(start)),pd(size(start),nk), &
     ad(size(start),nk),bd(size(start),nk)
 real(dp)::x,cdf,term,total,v,dv,da,db,surv,sin,base,change, &
     base_d(nk),change_d(nk),se,sh,se_d(nk),sh_d(nk)
 integer::j,k,l,b,nr
 nr=size(start)
 x=h*rate%v
 if(x<=0.or.x>700)error stop 'unsupported routing rate-duration'
 do l=1,L
   if(any(keys==l))cycle
   if(any(getd(start,l)/=0._dp).or.getd(left,l)/=0._dp.or. &
      getd(right,l)/=0._dp.or.getd(rate,l)/=0._dp) &
      error stop 'missing routing dependency'
 enddo
 p0(0)=exp(-x)
 do j=1,nr
   p0(j)=p0(j-1)*x/j
 enddo
 cdf=0
 do j=0,nr
   cdf=cdf+p0(j)
   if(j<x)then
     tail(j)=max(0._dp,1-cdf)
   else
     term=p0(j)*x/(j+1)
     total=term
     do k=j+2,10000
       term=term*x/k
       total=total+term
       if(term<=epsilon(1._dp)*total)exit
     enddo
     tail(j)=total
   endif
 enddo
 do j=0,nr-1
   v=p0(j)
   dv=-v
   if(j>0)dv=p0(j-1)-v
   pa(j+1)=v
   aa(j+1)=h*tail(j)/x
   bb(j+1)=h*(tail(j)-(j+1)*tail(j+1)/x)/x
   da=(h*v-aa(j+1))/x
   db=(aa(j+1)-2*bb(j+1))/x
   pd(j+1,:)=h*dv*extract(rate,keys)
   ad(j+1,:)=h*da*extract(rate,keys)
   bd(j+1,:)=h*db*extract(rate,keys)
 enddo
 change=right%v-left%v
 change_d=extract(right,keys)-extract(left,keys)
 se=h*left%v
 sh=(h/2)*(left%v+right%v)
 se_d=h*extract(left,keys)
 sh_d=(h/2)*(extract(left,keys)+extract(right,keys))
 sin=1
 do j=1,nr
   base=0
   base_d=0
   surv=1
   do k=j,1,-1
     b=j-k+1
     base=base+(surv*pa(b))*start(k)%v
     base_d=base_d+(surv*pd(b,:))*start(k)%v+ &
         (surv*pa(b))*extract(start(k),keys)
     if(k>1)surv=surv*(1-eta(k-1))
   enddo
   base=base+(sin*aa(j))*left%v
   base_d=base_d+(sin*ad(j,:))*left%v+ &
       (sin*aa(j))*extract(left,keys)
   euler(j)=pack_dual(base,keys,base_d)
   heun(j)=pack_dual(base+(sin*bb(j))*change,keys, &
       base_d+(sin*bd(j,:))*change+(sin*bb(j))*change_d)
   se=se+(start(j)%v-euler(j)%v)
   sh=sh+(start(j)%v-heun(j)%v)
   se_d=se_d+(extract(start(j),keys)-extract(euler(j),keys))
   sh_d=sh_d+(extract(start(j),keys)-extract(heun(j),keys))
   sin=sin*(1-eta(j))
 enddo
 ue=pack_dual(se/h,keys,se_d/h)
 uh=pack_dual(sh/h,keys,sh_d/h)
 end subroutine

 ! Integrate non-routing stores with RK2 and both cascades analytically.
 !
 ! INPUT ARGUMENTS:
 ! y : Current augmented state and native sensitivities.
 ! dt : Duration of the forcing segment (day).
 !
 ! OUTPUT ARGUMENTS:
 ! y : Accepted state, with next_h retained for the next segment.
 subroutine integrate(y,dt)
 type(dual),intent(inout)::y(:)
 real(dp),intent(in)::dt
 type(dual)::first(size(y)),second(size(y)),euler(size(y)), &
     heun(size(y)),left(2),right(2),ec(2),hc(2),saved
 real(dp)::t,h,endpoint,squared,err,ratio
 integer::trial,j,k
 integer,parameter::offset_r=8
 t=0
 do trial=1,100000
   endpoint=t+min(next_h,dt-t)
   h=endpoint-t
   if(h<=0)error stop 'RK2-AR step underflow'
   if(pilot)then
     call rates(y,first)
     euler=y+c(h)*first
     call rates(euler,second)
   else
     call rates(y,first,c([0._dp,0._dp]),left)
     euler=y+c(h)*first
     call rates(euler,second,c([0._dp,0._dp]),right)
     call route_pair(y(offset_r+1:offset_r+m),eta9,left(1), &
         right(1),h,euler(offset_r+1:offset_r+m), &
         heun(offset_r+1:offset_r+m),ec(1),hc(1))
     call route_pair(y(offset_r+m+1:ns),eta1,left(2),right(2),h, &
         euler(offset_r+m+1:ns),heun(offset_r+m+1:ns),ec(2),hc(2))
     call rates(y,first,ec)
     euler(:offset_r)=y(:offset_r)+c(h)*first(:offset_r)
     euler(ns+1:)=y(ns+1:)+c(h)*first(ns+1:)
     call rates(y,first,hc)
     saved=euler(offset_r)
     if(offset_r==14)euler(offset_r)=y(offset_r)+c(h)*first(offset_r)
     call rates(euler,second,hc)
     euler(offset_r)=saved
   endif
   squared=0
   do j=1,size(y)
     if(pilot.or.j<=offset_r.or.j>ns) &
         heun(j)=y(j)+c(.5_dp*h)*first(j)+c(.5_dp*h)*second(j)
     ratio=(heun(j)%v-euler(j)%v)/(atol+rtol*abs(heun(j)%v))
     squared=squared+ratio*ratio
     call accumulate_error(heun(j),euler(j),rtol,atol,squared)
   enddo
#ifdef PRIMAL_ONLY
    err=sqrt(squared/size(y))
#else
    err=sqrt(squared/(size(y)*(1+L)))
#endif
   next_h=.2_dp*h
   if(ieee_is_finite(err))then
     if(err==0)then
       next_h=5*h
     else
       next_h=h*min(5._dp,max(.2_dp,.9_dp/sqrt(err)))
     endif
   endif
   if(err<=1)then
     y=heun
     t=endpoint
     if(dt-t<=10*epsilon(1._dp)*dt)return
   endif
 enddo
 error stop 'RK2-AR step limit'
 end subroutine

 end subroutine
end module
