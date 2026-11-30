def squareroot(inputno:float):
    precision= 20
    inputstring=str(inputno).replace(".","/")

    def pairing(inputstr):
        nondecimallen=0
        while inputstr[nondecimallen]!="/":
            nondecimallen+=1

        lendecimal= len(inputstr)-nondecimallen-1
        if lendecimal%2 !=0:
            inputstr+="0"
            lendecimal+=1
            
        t=0
        nondecimal=[]
        if nondecimallen%2!=0:
            nondecimal.append(int(inputstr[0]))
            t = 1

        while t<nondecimallen:
            nondecimal.append(int(inputstr[t])*10+int(inputstr[t+1]))
            t+=2

        u=nondecimallen+1
        decimal=[]
        while u<len(inputstr):
            decimal.append(int(inputstr[u])*10+int(inputstr[u+1]))
            u+=2

        return nondecimal,decimal,lendecimal

    def sqrt(nondecimal, decimal,precision):
        decimal +=  ([00] * precision)
        pairs = nondecimal + decimal
        root = 0
        remainder = 0
        answer = ""

        for i in range(len(pairs)):
            remainder = remainder * 100 + pairs[i]

            for digit in range(9, -1, -1):
                j = (20 * root + digit) * digit

                if j <= remainder:
                    break

            remainder -= j
            root = root * 10 + digit
            answer += str(digit)

            if i == len(nondecimal) - 1 and len(decimal) > 0:
                answer += "."

        return answer

    wholeno,decimalno,lendecimal=pairing(inputstring)
    noofpairs=lendecimal//2
    return sqrt(wholeno,decimalno,precision-noofpairs)

