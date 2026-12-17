# ΠΤΥΧΙΑΚΉ ΕΡΓΑΣΊΑ - ΑΝΤΩΝΙΟΥ ΔΗΜΗΤΡΙΟΣ 3230111
# ΔΗΜΗΟΥΡΓΊΑ ΤΗΣ ΤΟΠΟΛΟΓΙΑΣ ΤΟΥ ΔΙΚΤΥΟΥ ΤΟΥ ΚΕΦΑΛΑΙΟΥ 2.3

from mininet.topo import Topo


class TOPOLOGY2( Topo ):

    def build( self ):
        
        #  ΔΗΜΙΟΥΡΓΊΑ Switches)
        s1 = self.addSwitch( 's1' ) # Core Switch
        s2 = self.addSwitch( 's2' ) # Edge Switch 1
        s3 = self.addSwitch( 's3' ) # Edge Switch 2

        # ΔΗΜΗΟΥΡΓΊΑ ΤΩΝ 5Hosts ---
        h1 = self.addHost( 'h1' ) #  User 1
        h2 = self.addHost( 'h2' ) # User 2
        
        h3 = self.addHost( 'h3' ) # Web Server - ΠΙΘΑΝΟ ΘΎΜΑ
        h4 = self.addHost( 'h4' ) # Secondary Server BACK UP
        h5 = self.addHost( 'h5' ) # Attacker

        # ΔΗΜΙΟΥΡΓΊΑ ΣΥΝΔΈΣΕΩΝ ΠΟΥ ΠΕΡΙΓΑΦΟΝΤΑΙ ΣΤΟ ΣΧΉΜΑ
        
        # Σύνδεση των s2, s3 πάνω στο Core Switch s1
        self.addLink( s2, s1 )
        self.addLink( s3, s1 )

        # Σύνδεση των   h1, h2, h5 στο  Switch 1  ΔΗΛΑΔΗ ΣΤΟ s2
        self.addLink( h1, s2 )
        self.addLink( h2, s2 )
        self.addLink( h5, s2 )
        

        # Σύνδεση των h3, h4 στο Edge Switch 2 = s3
        self.addLink( h3, s3 )
        self.addLink( h4, s3 ) 

# ΔΗΛΩΣΗ ΤΗΣ ΑΡΧΙΤΕΚΤΟΝΙΚΗΣ για χρηση εντολης στο mininet
topos = { 'MiniTopology2': ( lambda: TOPOLOGY2() ) }