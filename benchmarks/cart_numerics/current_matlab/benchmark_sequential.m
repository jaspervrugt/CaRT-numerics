function benchmark_sequential(folder,mode)
    files = dir(fullfile(folder,'*.input'));
    smoke = strcmp(mode,'smoke');
    for idx = 1:numel(files)
        fi = fullfile(folder,files(idx).name);
        stem = erase(files(idx).name,'.input');
        dest = fullfile(folder,[stem,'.matlab_',mode]);
        if isfile(dest)
            continue;
        end
        try
            h = fopen(fi,'rb','ieee-le');
            hdr = fread(h,3,'int32');
            n = hdr(1);
            np = hdr(2);
            joint = logical(hdr(3));
            f = reshape(fread(h,n*4,'double'),n,4);
            z = fread(h,5,'double');
            a = fread(h,5,'double');
            p = fread(h,np,'double');
            seed = fread(h,np,'double');
            fclose(h);
            cart_sequential(f(1:8,:),z,a,p,joint,seed);
            if smoke
                f = f(1:30,:);
            end
            times = zeros(1,1+2*~smoke);
            for r = 1:numel(times)
                tic;
                [q,J] = cart_sequential(f,z,a,p,joint,seed);
                times(r) = toc;
                fprintf('%s rep %d %.6f\n',stem,r,times(r));
            end
            h = fopen(dest,'wb','ieee-le');
            fwrite(h,[times(:);q(:);J(:)],'double');
            fclose(h);
        catch ME
            h = fopen([dest,'.error'],'wt');
            fprintf(h,'%s',getReport(ME,'extended'));
            fclose(h);
            fprintf('%s ERROR: %s\n',stem,ME.message);
        end
    end
end
